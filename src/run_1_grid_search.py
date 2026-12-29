"""
Griglia di modelli: livello, dimensione e seed. Qual e' il modello piu' piccolo che impara ancora la grammatica?

Per ogni (livello, n_layers, n_heads, n_embd) della griglia e per ogni seed ottiene un modello e lo valuta sul test set.
Se il checkpoint del punto esiste gia' con la stessa configurazione, il training si salta e si ricarica il modello.
Altrimenti si addestra e si salva il checkpoint in trainer.build_checkpoint_path, che run_2_golden_evaluation, run_2_inference e run_2_head_analysis leggono.
Con GRID_SPLIT_MODES che contiene sia SplitMode.COMPOSITIONAL sia SplitMode.RANDOM, per ogni punto e seed si addestrano due modelli: uno con test composizionale e uno con test random.
Le tabelle e la configurazione scelta si stampano separate per modo di split, nell'ordine di GRID_SPLIT_MODES (prima il composizionale, poi il random).
Con il test random la configurazione scelta e' solo un riferimento, perche' il vincolo e' soddisfatto quasi per costruzione.
Per ogni checkpoint salva accanto il grafico di train, validation e test loss (report.loss_plot_path).
Vincolo: accordo e selezione sul test set a 1.0. Per ogni livello si sceglie la configurazione piu' piccola che lo rispetta
su tutti i seed (vedi find_smallest_config).
Ai livelli senza accordo o senza selezione il vincolo non puo' essere soddisfatto, e la colonna dei seed lo mostra.
Il golden set non si valuta qui: e' il controllo finale di run_2_golden_evaluation.py, che la configurazione scelta deve superare.
Con SUMMARY_ONLY = True (costante definita sopra il blocco __main__) il training si salta: si ricaricano i checkpoint esistenti e si passa alla comparazione.
In quel caso un checkpoint mancante o non piu' valido interrompe l'esecuzione con errore, e i grafici delle loss non si disegnano.
All'avvio, con SUMMARY_ONLY = False, stampa quanti checkpoint mancano, cioe' i training sicuri (print_training_estimate).
Output:
  - una riga per configurazione, con media +/- std sui seed (print_config_table);
  - la configurazione scelta per ogni livello (print_selected_configs);
  - per ogni modo di split, in checkpoints/: un solo file Excel con un foglio per tabella (export_split_tables).
Il dettaglio di ogni singolo modello e' nel suo grafico delle loss.
"""
import itertools
import os
import time
from dataclasses import dataclass, replace
from datetime import datetime, timedelta

from config import GRID_SEEDS, GridPoint, TrainConfig, build_point_cfg
from entropy import compute_corpus_entropy, compute_train_entropy, grammar_entropy
from export import EXCEL_SUFFIX, Table, build_export_path, write_excel
from formatting import format_duration, format_seed
from grammar import GrammarLevel
from metrics import evaluate
from report import format_mean_std, format_min_max, is_loss_plot_up_to_date, loss_plot_path, plot_history, print_table
from split import SplitMode
from trainer import RunState, build_checkpoint_path, load_grid_checkpoint, load_or_train

# dimensione minima di ogni head (n_embd / n_heads)
MIN_HEAD_DIM = 4

# nomi delle due tabelle esportate, usati come nomi dei fogli Excel
CONFIG_TABLE_NAME = "config"
SELECTED_TABLE_NAME = "selected"

# testo della tabella della scelta per un livello senza configurazione che rispetti il vincolo
NO_SELECTION_TEXT = "nessuna"

# formato dell'ora stimata di fine: ore:minuti e poi la data giorno/mese/anno, perche' la griglia puo' durare piu' di un giorno
ETA_FORMAT = "%H:%M %d/%m/%Y"

def build_grid(grammar_levels_values: tuple[GrammarLevel, ...], layers_values: tuple[int, ...], heads_values: tuple[int, ...],
               embeddings_values: tuple[int, ...], min_head_dim: int) -> list[GridPoint]:
    """Griglia ordinata per grammar level, embd, layers, heads (l'ultimo varia piu' in fretta): scarta le combinazioni con n_embd non divisibile per n_heads 
    o con head piu' strette di min_head_dim."""
    grid: list[GridPoint] = []
    for glevel, embd, layers, heads in itertools.product(grammar_levels_values, embeddings_values, layers_values, heads_values):
        if embd % heads != 0 or embd // heads < min_head_dim:
            continue
        grid.append(GridPoint(grammar_level=glevel, n_embd=embd, n_layers=layers, n_heads=heads))
    return grid


@dataclass
class GridRunRow:
    """Risultati di un modello della griglia, appena addestrato o ricaricato.
    I campi con prefisso train sono misurati sul training set, quelli con prefisso test sul test set."""
    cfg: TrainConfig
    n_params: int
    # epoche di training completate al best step, ad esempio 2.5 = a meta' della terza epoca
    best_epoch: float
    train_loss: float
    # distanza della loss sul training set dal pavimento (l'entropia del training set): 0 = il modello ha memorizzato il training
    train_gap: float
    # come train_gap, per un modello ideale che conosce la grammatica intera: il valore a cui punta chi generalizza
    # non e' 0, perche' nel training ogni soggetto compare solo con alcuni verbi, mentre la grammatica li ammette tutti
    train_ideal_gap: float
    test_loss_gap: float
    test_subject_verb_agreement: float
    test_verb_object_selection: float


def build_run_row(run_state: RunState, train_floor: float, test_entropy: float) -> GridRunRow:
    """Riga di un modello, appena addestrato o ricaricato: metriche sul training set (loss e gap) e sul test set.
    train_floor e' l'entropia del training set di run_state (vedi entropy.compute_train_entropy).
    test_entropy e' l'entropia della grammatica sulle frasi del test set di run_state (vedi entropy.grammar_entropy)."""
    cfg = run_state.cfg
    n_params = sum(p.numel() for p in run_state.model.parameters())

    # sul training set il pavimento e' l'entropia contata sul solo training set: la loss minima di chi memorizza.
    # Il modello ideale ha la distribuzione della grammatica intera, e non raggiunge il pavimento.
    train_batch = run_state.encoded.train
    # la train loss al best step e' gia' nella history, e coincide con quella dei pesi ripristinati al best step
    best_step, train_loss, _best_val_loss, _best_test_loss = run_state.best_entry()
    train_ideal = grammar_entropy(cfg.level, train_batch, run_state.tok)

    # le frasi del test set diventano tensori (x, y, role) con token id, padding e ruolo grammaticale di ogni token
    test_batch = run_state.encoded.test
    # un solo forward del modello sul test set, da cui si ricavano loss, accordo soggetto-verbo e selezione verbo-oggetto
    test = evaluate(run_state.model, test_batch, run_state.tok)

    # il best step in step grezzi non dice a che punto del training si trova
    # senza conoscere il numero di step per epoca
    best_epoch = best_step / run_state.steps_per_epoch()

    return GridRunRow(
        cfg=cfg,
        n_params=n_params,
        best_epoch=best_epoch,
        train_loss=train_loss,
        train_gap=train_loss - train_floor,
        train_ideal_gap=train_ideal - train_floor,
        test_loss_gap=test.loss - test_entropy,
        test_subject_verb_agreement=test.subject_verb_agreement,
        test_verb_object_selection=test.verb_object_selection,
    )


def plot_history_if_missing(res: RunState, checkpoint_path: str, train_entropy: float, test_entropy: float) -> None:
    """Salva il grafico delle loss di un checkpoint solo se manca o e' piu' vecchio del checkpoint (vedi report.is_loss_plot_up_to_date).
    L'entropia dell'intero corpus serve solo al grafico, quindi si calcola solo quando il grafico va disegnato."""
    if is_loss_plot_up_to_date(checkpoint_path):
        print(f"grafico {os.path.basename(loss_plot_path(checkpoint_path))} gia' presente, disegno saltato.")
        return
    # l'entropia dell'intero corpus dipende solo dal livello: compute_corpus_entropy la calcola una volta per livello
    corpus_entropy = compute_corpus_entropy(res.cfg.level, res.tok, res.model.context_window, res.device)
    plot_history(res, loss_plot_path(checkpoint_path), train_entropy, test_entropy, corpus_entropy)


def build_run_cfgs(cfg: TrainConfig, grid: list[GridPoint], seeds: tuple[int, ...],
                   split_modes: tuple[SplitMode, ...]) -> list[TrainConfig]:
    """La TrainConfig di ogni modello della griglia: per ogni punto, per ogni seed e per ogni modo di split di split_modes.
    E' l'unico punto che costruisce queste configurazioni, e ne fissa l'ordine: lo usano sia grid_train sia load_grid_rows."""
    run_cfgs: list[TrainConfig] = []
    for point in grid:
        for seed in seeds:
            for split_mode in split_modes:
                run_cfgs.append(replace(build_point_cfg(cfg, point), seed=seed, split_mode=split_mode))
    return run_cfgs


def print_run_header(index: int, n_runs: int, progress_text: str, run_cfg: TrainConfig) -> None:
    """Intestazione di un modello della griglia, su due righe.
    La prima riga ha l'indice, il totale e progress_text dentro le parentesi quadre, ad esempio [3/40 | mancanti (stima): 8 | ...].
    La seconda riga descrive il modello, ad esempio G4 n_embd=32 n_layers=1 n_heads=2 seed=0x0000cafe split_mode=RANDOM."""
    header = f"\n[{index}/{n_runs} | {progress_text}] "
    print(header)
    header = (f"{run_cfg.level.name} n_embd={run_cfg.n_embd} n_layers={run_cfg.n_layers} n_heads={run_cfg.n_heads} "
               f"seed={format_seed(run_cfg.seed)} split_mode={run_cfg.split_mode.name}")
    print(header)


def compute_run_entropies(res: RunState) -> tuple[float, float]:
    """Entropia del training set e entropia del test set di un modello, nell'ordine, stampate.
    La prima dipende dal seed (cambia lo split), la seconda e' l'entropia della grammatica sulle frasi del test set di questo seed."""
    train_entropy = compute_train_entropy(res.splits.train, res.encoded.train, res.tok)
    print(f"entropia del training set: {train_entropy:.4f}")
    test_entropy = grammar_entropy(res.cfg.level, res.encoded.test, res.tok)
    print(f"entropia del test set: {test_entropy:.4f}")
    return train_entropy, test_entropy


def count_missing_checkpoints(run_cfgs: list[TrainConfig]) -> int:
    """Numero di configurazioni di run_cfgs il cui file di checkpoint non esiste, cioe' i training sicuri.
    Si controlla solo l'esistenza del file: un checkpoint presente ma con configurazione o corpus cambiati
    viene riaddestrato da load_or_train, quindi i training effettivi possono essere piu' di quelli contati."""
    n_missing = 0
    for run_cfg in run_cfgs:
        if not os.path.exists(build_checkpoint_path(run_cfg)):
            n_missing += 1
    return n_missing


def print_training_estimate(n_models: int, n_missing: int) -> None:
    """Stampa la stima dei training da fare prima di partire: n_missing e' il risultato di count_missing_checkpoints."""
    n_present = n_models - n_missing
    print(f"modelli della griglia: {n_models}")
    print(f"checkpoint presenti, da riutilizzare: {n_present}")
    print(f"checkpoint mancanti, da addestrare: {n_missing}")
    print("stima per difetto: un checkpoint presente con configurazione o corpus cambiati viene riaddestrato.")


def build_training_progress_text(n_trainings_done: int, n_trainings_estimated: int, elapsed_seconds: float) -> str:
    """Testo con gli addestramenti che mancano, il tempo rimanente stimato e l'ora stimata di fine (ETA).
    Ad esempio 5 completati su 359 stimati dopo 600 secondi, alle 10:00 del 05/11/2026 ->
    "mancanti (stima): 354 | tempo rimanente (stima): 11h 48m 00s | ETA: 21:48 05/11/2026".
    Il tempo rimanente e' proporzionale: elapsed_seconds / n_trainings_done * addestramenti mancanti.
    L'ora di fine e' l'ora attuale piu' il tempo rimanente.
    Senza nessun addestramento completato la proporzione non e' calcolabile, e tempo rimanente e ora di fine non sono definiti.
    Con la stima per difetto di count_missing_checkpoints anche questi valori possono essere sottostimati."""
    n_remaining = n_trainings_estimated - n_trainings_done
    if n_trainings_done == 0:
        remaining_text = "..."
        eta_text = "..."
    else:
        remaining_seconds = elapsed_seconds / n_trainings_done * max(n_remaining, 0)
        remaining_text = format_duration(remaining_seconds)
        eta_text = (datetime.now() + timedelta(seconds=remaining_seconds)).strftime(ETA_FORMAT)
    return f"mancanti (stima): {n_remaining} | tempo rimanente (stima): {remaining_text} | ETA: {eta_text}"


def grid_train(run_cfgs: list[TrainConfig], n_trainings_estimated: int, start_time: float) -> list[GridRunRow]:
    """Per ogni configurazione di run_cfgs (vedi build_run_cfgs) addestra (o ricarica) il modello,
    ne salva il grafico delle loss e ne raccoglie la riga.
    Nell'intestazione di ogni modello, dopo l'indice, scrive quanti addestramenti mancano rispetto a n_trainings_estimated (count_missing_checkpoints).
    Un modello conta come addestramento se il suo file di checkpoint manca prima di load_or_train.
    Accanto a questo numero scrive il tempo rimanente stimato, proporzionale al tempo trascorso da start_time (time.perf_counter() all'avvio).
    Il modo di split di una riga e' in row.cfg.split_mode."""
    rows: list[GridRunRow] = []
    n_trainings_done = 0
    for run_cfg in run_cfgs:
        elapsed_seconds = time.perf_counter() - start_time
        progress_text = build_training_progress_text(n_trainings_done, n_trainings_estimated, elapsed_seconds)
        print_run_header(len(rows) + 1, len(run_cfgs), progress_text, run_cfg)
        checkpoint_path = build_checkpoint_path(run_cfg)
        print(f"checkpoint: {os.path.basename(checkpoint_path)}")
        is_training = not os.path.exists(checkpoint_path)
        res = load_or_train(run_cfg)
        if is_training:
            n_trainings_done += 1
        # le entropie si calcolano una volta sola: le usano sia il grafico sia la riga
        train_entropy, test_entropy = compute_run_entropies(res)
        # la history e' nel checkpoint: il grafico si rigenera anche per un modello ricaricato, ma solo se manca
        plot_history_if_missing(res, checkpoint_path, train_entropy, test_entropy)
        # la riga si calcola subito e non si conserva il RunState, che contiene l'intero corpus
        rows.append(build_run_row(res, train_entropy, test_entropy))
    return rows


def load_grid_rows(run_cfgs: list[TrainConfig]) -> list[GridRunRow]:
    """Per ogni configurazione di run_cfgs (vedi build_run_cfgs) ricarica il checkpoint e ne raccoglie la riga, senza mai addestrare.
    Non disegna i grafici delle loss, che appartengono alla fase di training.
    Se un checkpoint manca o non e' piu' valido, load_grid_checkpoint solleva l'errore e la comparazione si interrompe."""
    rows: list[GridRunRow] = []
    # la comparazione non addestra: non ha training fatti, attesi ne' tempo trascorso da misurare
    progress_text = build_training_progress_text(n_trainings_done=0, n_trainings_estimated=0, elapsed_seconds=0.0)
    for run_cfg in run_cfgs:
        print_run_header(len(rows) + 1, len(run_cfgs), progress_text, run_cfg)
        res = load_grid_checkpoint(run_cfg)
        train_entropy, test_entropy = compute_run_entropies(res)
        rows.append(build_run_row(res, train_entropy, test_entropy))
    return rows


def select_rows_by_split_mode(rows: list[GridRunRow], split_mode: SplitMode) -> list[GridRunRow]:
    """Le righe di rows addestrate con il modo di split indicato, nello stesso ordine.
    Serve a tenere separati i modelli composizionali e random: i due tipi non vanno mai mediati insieme sui seed."""
    mode_rows: list[GridRunRow] = []
    for row in rows:
        if row.cfg.split_mode == split_mode:
            mode_rows.append(row)
    return mode_rows


def build_config_to_rows(rows: list[GridRunRow]) -> dict[GridPoint, list[GridRunRow]]:
    """Mappa da configurazione (GridPoint) alle righe dei suoi modelli, uno per seed.
    Ad esempio GridPoint(grammar_level=GrammarLevel.G4, n_embd=32, n_layers=1, n_heads=2) -> [riga con il primo seed, riga con il secondo seed].
    Le configurazioni restano nell'ordine di rows."""
    config_to_rows: dict[GridPoint, list[GridRunRow]] = {}
    for row in rows:
        config = GridPoint(grammar_level=row.cfg.level, n_embd=row.cfg.n_embd, n_layers=row.cfg.n_layers, n_heads=row.cfg.n_heads)
        if config not in config_to_rows:
            config_to_rows[config] = []
        config_to_rows[config].append(row)
    return config_to_rows


def is_constraint_satisfied(row: GridRunRow) -> bool:
    """Vincolo dell'esperimento: accordo e selezione sul test set entrambi a 1.0."""
    return row.test_subject_verb_agreement == 1.0 and row.test_verb_object_selection == 1.0


def count_satisfied_seeds(config_rows: list[GridRunRow]) -> int:
    """Numero di seed della configurazione che rispettano il vincolo, ad esempio 3 se su 4 seed uno solo lo viola."""
    n_satisfied = 0
    for row in config_rows:
        if is_constraint_satisfied(row):
            n_satisfied += 1
    return n_satisfied


def build_sort_key(params_and_config: tuple[int, GridPoint]) -> tuple[int, int, int, int]:
    """Chiave di ordinamento di una configurazione: prima i parametri, poi n_embd, n_layers, n_heads.
    I parametri non bastano: il numero di head non cambia i parametri, quindi (1 layer, 2 head, 32 embd)
    e (1 layer, 4 head, 32 embd) ne hanno lo stesso numero.
    A parita' di parametri vince la configurazione con meno embd, poi con meno layer, poi con meno head.
    Il livello non entra nella chiave, perche' GrammarLevel non e' ordinabile."""
    n_params, config = params_and_config
    return (n_params, config.n_embd, config.n_layers, config.n_heads)


def find_smallest_config(level_configs: list[GridPoint],
                         config_to_rows: dict[GridPoint, list[GridRunRow]]) -> GridPoint | None:
    """Configurazione di level_configs con meno parametri che rispetta il vincolo su tutti i seed.
    Restituisce None se non esiste.
    Le configurazioni piu' grandi non contano: possono fallire anche quando una piu' piccola passa."""
    params_and_configs: list[tuple[int, GridPoint]] = []
    for config in level_configs:
        config_rows = config_to_rows[config]
        if count_satisfied_seeds(config_rows) == len(config_rows):
            params_and_configs.append((config_rows[0].n_params, config))
    if not params_and_configs:
        return None
    _n_params, config = min(params_and_configs, key=build_sort_key)
    return config


def build_level_to_selected_config(config_to_rows: dict[GridPoint, list[GridRunRow]]) -> dict[GrammarLevel, GridPoint | None]:
    """Mappa da livello alla configurazione scelta (vedi find_smallest_config), oppure None se nessuna la rispetta.
    Ad esempio GrammarLevel.G4 -> GridPoint(grammar_level=GrammarLevel.G4, n_embd=16, n_layers=1, n_heads=2), e GrammarLevel.G0 -> None.
    Ai livelli senza accordo o senza selezione il vincolo non puo' essere soddisfatto, quindi la scelta e' sempre None.
    I livelli restano nell'ordine di config_to_rows."""
    level_to_configs: dict[GrammarLevel, list[GridPoint]] = {}
    for config in config_to_rows:
        if config.grammar_level not in level_to_configs:
            level_to_configs[config.grammar_level] = []
        level_to_configs[config.grammar_level].append(config)

    level_to_selected: dict[GrammarLevel, GridPoint | None] = {}
    for level, level_configs in level_to_configs.items():
        level_to_selected[level] = find_smallest_config(level_configs, config_to_rows)
    return level_to_selected


def print_selected_configs(rows: list[GridRunRow]) -> None:
    """Stampa per ogni livello la configurazione scelta (vedi build_level_to_selected_config), oppure "nessuna"."""
    print("\n=== Configurazione scelta per livello (la piu' piccola che rispetta il vincolo su tutti i seed) ===")
    config_to_rows = build_config_to_rows(rows)
    level_to_selected = build_level_to_selected_config(config_to_rows)
    for level, selected in level_to_selected.items():
        if selected is None:
            print(f"{level.name}: {NO_SELECTION_TEXT}")
            continue
        n_params = config_to_rows[selected][0].n_params
        print(f"{level.name}: n_embd={selected.n_embd} n_layers={selected.n_layers} n_heads={selected.n_heads} "
              f"({n_params:,} parametri)")


def build_selected_table(rows: list[GridRunRow]) -> Table:
    """Tabella della configurazione scelta, una riga per livello (vedi build_level_to_selected_config).
    Ai livelli senza configurazione scelta la riga ha "nessuna" nella colonna dei layer e le altre colonne vuote."""
    header = ("liv", "layers", "heads", "embd", "params")
    table_rows: list[tuple[str, ...]] = []
    config_to_rows = build_config_to_rows(rows)
    level_to_selected = build_level_to_selected_config(config_to_rows)
    for level, selected in level_to_selected.items():
        if selected is None:
            table_rows.append((level.name, NO_SELECTION_TEXT, "", "", ""))
            continue
        n_params = config_to_rows[selected][0].n_params
        table_rows.append((level.name, str(selected.n_layers), str(selected.n_heads), str(selected.n_embd), f"{n_params:,}"))
    return Table(name=SELECTED_TABLE_NAME, header=header, rows=table_rows)


def build_config_table(rows: list[GridRunRow]) -> Table:
    """Tabella riassuntiva, una riga per configurazione, con media +/- std sui seed (i valori di partenza sono descritti in GridRunRow)."""
    header = ("liv", "layers", "heads", "embd", "params", "seeds tset-SV&VO=1", "best-epoch",
              "train-loss", "train-gap", "train-gap ideale", "tset-loss-gap", "tset-SV agreement",
              "tset-VO selection")
    table_rows: list[tuple[str, ...]] = []
    config_to_rows = build_config_to_rows(rows)
    for config_rows in config_to_rows.values():
        # tutti i seed di una configurazione hanno la stessa architettura: la si legge dalla prima riga
        first_row = config_rows[0]
        n_seeds = len(config_rows)
        n_satisfied = count_satisfied_seeds(config_rows)

        # una lista di valori per ogni metrica, un valore per ogni seed
        best_epochs = [row.best_epoch for row in config_rows]
        train_losses = [row.train_loss for row in config_rows]
        train_gaps = [row.train_gap for row in config_rows]
        train_ideal_gaps = [row.train_ideal_gap for row in config_rows]
        loss_gaps = [row.test_loss_gap for row in config_rows]
        agreements = [row.test_subject_verb_agreement for row in config_rows]
        selections = [row.test_verb_object_selection for row in config_rows]

        table_rows.append((
            first_row.cfg.level.name, str(first_row.cfg.n_layers), str(first_row.cfg.n_heads),
            str(first_row.cfg.n_embd),
            f"{first_row.n_params:,}",
            f"{n_satisfied}/{n_seeds}",
            format_min_max(best_epochs, 1),
            format_mean_std(train_losses, False, 4),
            format_mean_std(train_gaps, True, 4),
            format_mean_std(train_ideal_gaps, True, 4),
            format_mean_std(loss_gaps, True, 4),
            format_mean_std(agreements, False, 4),
            format_mean_std(selections, False, 4),
        ))
    return Table(name=CONFIG_TABLE_NAME, header=header, rows=table_rows)


def print_config_table(rows: list[GridRunRow]) -> None:
    """Stampa la tabella riassuntiva (vedi build_config_table)."""
    print("\n=== Griglia: riepilogo per configurazione (media +/- std sui seed) ===")
    table = build_config_table(rows)
    print_table(table.header, table.rows)


def export_split_tables(split_mode: SplitMode, mode_rows: list[GridRunRow]) -> None:
    """Esporta le tabelle di un modo di split in un solo file Excel, con un foglio per tabella (config e selected).
    Il suffisso del nome e' il nome del SplitMode, ad esempio SplitMode.RANDOM -> grid_RANDOM.xlsx.
    I modelli dei due modi di split non finiscono mai nello stesso file."""
    tables = [build_config_table(mode_rows), build_selected_table(mode_rows)]
    write_excel(build_export_path(f"grid_{split_mode.name}{EXCEL_SUFFIX}"), tables)


# valori della griglia, i seed sono in config.GRID_SEEDS perche' li leggono anche gli script run_2_*
GRID_LEVELS = (GrammarLevel.G0, GrammarLevel.G1, GrammarLevel.G2, GrammarLevel.G3, GrammarLevel.G4)
GRID_N_EMBD = (16, 32, 64)
GRID_N_LAYERS = (1, 2)
GRID_N_HEADS = (2, 4)
GRID_SPLIT_MODES = (SplitMode.COMPOSITIONAL, SplitMode.RANDOM)

# True salta il training e passa direttamente alla creazione della tabella riepilogativa.
# Ricarica i checkpoint esistenti, stampa ed esporta le tabelle.
# Se un checkpoint manca o non e' piu' valido, la comparazione si interrompe con errore.
SUMMARY_ONLY = False


if __name__ == "__main__":
    cfg = TrainConfig()
    grid = build_grid(grammar_levels_values=GRID_LEVELS, layers_values=GRID_N_LAYERS, heads_values=GRID_N_HEADS,
                      embeddings_values=GRID_N_EMBD, min_head_dim=MIN_HEAD_DIM)
    t0 = time.perf_counter()

    run_cfgs = build_run_cfgs(cfg=cfg, grid=grid, seeds=GRID_SEEDS, split_modes=GRID_SPLIT_MODES)
    if SUMMARY_ONLY:
        rows = load_grid_rows(run_cfgs=run_cfgs)
    else:
        n_trainings_estimated = count_missing_checkpoints(run_cfgs=run_cfgs)
        print_training_estimate(n_models=len(run_cfgs), n_missing=n_trainings_estimated)
        rows = grid_train(run_cfgs=run_cfgs, n_trainings_estimated=n_trainings_estimated, start_time=t0)
    # un riepilogo per ogni modo di split di GRID_SPLIT_MODES, nello stesso ordine
    for split_mode in GRID_SPLIT_MODES:
        print(f"\n######## SPLIT {split_mode.label().upper()} ########")
        mode_rows = select_rows_by_split_mode(rows, split_mode)
        print_config_table(mode_rows)

        # con lo split random la configurazione scelta e' solo un riferimento e non un risultato.
        # con il test random accordo e selezione arrivano a 1.0 quasi per costruzione,
        # perche' le combinazioni (soggetto, verbo) del test compaiono gia' nel training.
        # la scelta cade quindi quasi sempre sulla configurazione piu' piccola, qualunque sia la sua capacita' di generalizzare.
        # il confronto con la scelta composizionale mostra quanto il test random sia meno selettivo.
        print_selected_configs(mode_rows)
        export_split_tables(split_mode, mode_rows)

    print(f"\ntempo totale: {format_duration(time.perf_counter() - t0)}")
