"""
Richiede che i checkpoint esistano.

Per ogni livello di CHOSEN_CONFIGS (config.py) carica il checkpoint della configurazione scelta a mano per quel livello.
Per ogni seed di GRID_SEEDS valuta le metriche sul golden set.
Per ogni livello stampa il golden set di ogni seed e la media +/- std sui seed.
Le stesse tabelle si esportano in checkpoints/golden_evaluation_COMPOSITIONAL.xlsx, con un foglio per livello.

La configurazione di ogni livello si sceglie a mano guardando i risultati di run_1_grid_search.
Il golden set non partecipa alla scelta: si guarda solo dopo, e un livello ha una sola configurazione da valutare.

Il golden set e' il controllo finale: la configurazione scelta da run_1 deve passarlo.
Se lo fallisce, si passa alla configurazione successiva, e il golden set non e' piu' imparziale per quella nuova.
"""
from dataclasses import replace

from config import CHOSEN_CONFIGS, GRID_SEEDS, GridPoint, TrainConfig, build_point_cfg
from entropy import grammar_entropy
from export import EXCEL_SUFFIX, Table, build_export_path, write_excel
from formatting import format_seed
from grammar import GrammarLevel
from metrics import Metrics, evaluate
from report import format_mean_std, print_table
from split import SplitMode
from trainer import RunState, load_grid_checkpoint

# prima parte del nome del file Excel esportato, seguita dal suffisso del modo di split
GOLDEN_FILE_PREFIX = "golden_evaluation"


def evaluate_golden(run_state: RunState) -> tuple[Metrics, float]:
    """Restituisce le metriche del golden set e l'entropia sulle stesse frasi.
    Che il golden set sia stato escluso dal training e' gia' verificato al caricamento del checkpoint."""
    print("\n--- GOLDEN SET ---")
    print(f"GOLDEN SET escluso dal training: {len(run_state.splits.golden)} frasi")

    golden_batch = run_state.encoded.golden
    m = evaluate(run_state.model, golden_batch, run_state.tok)
    entropy = grammar_entropy(run_state.cfg.level, golden_batch, run_state.tok)
    return m, entropy


def build_golden_table(level: GrammarLevel, seeds: tuple[int, ...], golden_results: list[tuple[Metrics, float]]) -> Table:
    """Tabella del golden set di un livello: una riga per seed, piu' una riga con media +/- std sui seed.
    Il nome della tabella e' il nome del livello, ad esempio GrammarLevel.G2 -> "G2", e diventa il nome del foglio Excel."""
    header = ("seed", "loss", "loss-gap", "SV agreement", "VO selection")
    # una lista di valori per ogni colonna numerica, un valore per ogni seed
    losses: list[float] = []
    loss_gaps: list[float] = []
    agreements: list[float] = []
    selections: list[float] = []
    rows: list[tuple[str, ...]] = []
    for seed, (m, entropy) in zip(seeds, golden_results):
        losses.append(m.loss)
        loss_gap = m.loss - entropy
        loss_gaps.append(loss_gap)
        agreements.append(m.subject_verb_agreement)
        selections.append(m.verb_object_selection)
        rows.append((format_seed(seed), f"{m.loss:.4f}", f"{loss_gap:+.4f}",
                     f"{m.subject_verb_agreement:.4f}", f"{m.verb_object_selection:.4f}"))
    rows.append(("media +/- std",
                 format_mean_std(losses, False, 4),
                 format_mean_std(loss_gaps, True, 4),
                 format_mean_std(agreements, False, 4),
                 format_mean_std(selections, False, 4)))
    return Table(name=level.name, header=header, rows=rows)


def print_golden_table(level: GrammarLevel, table: Table) -> None:
    """Stampa la tabella del golden set di un livello (vedi build_golden_table)."""
    print(f"\n=== GOLDEN SET {level.name}: un seed per riga e media +/- std sui seed ===")
    print_table(table.header, table.rows)


def check_golden_generalization(cfg: TrainConfig, seeds: tuple[int, ...]) -> Table:
    """Per ogni seed: metriche sul golden set, poi la tabella riassuntiva, che viene stampata e restituita.
    cfg indica la configurazione scelta (livello, n_layers, n_heads, n_embd): il suo seed viene sostituito da ogni seed di seeds."""
    print("Controllo finale: la configurazione scelta da run_1 deve superare il golden set.")
    golden_results: list[tuple[Metrics, float]] = []
    for seed in seeds:
        # l'intestazione si stampa prima di load_grid_checkpoint, che stampa a sua volta la costruzione del corpus
        print(f"\n========== seed {format_seed(seed)} ==========")
        run_state : RunState = load_grid_checkpoint(replace(cfg, seed=seed))
        print(f"livello {run_state.cfg.level.name} | n_layers={run_state.cfg.n_layers} n_heads={run_state.cfg.n_heads} "
              f"n_embd={run_state.cfg.n_embd} | vocab {run_state.tok.vocab_size()} | context_window {run_state.model.context_window}")
        best_step, _best_train_loss, best_val_loss, _best_test_loss = run_state.best_entry()
        print(f"pesi dello step {best_step} (val loss {best_val_loss:.4f})")
        golden_results.append(evaluate_golden(run_state))

    table = build_golden_table(cfg.level, seeds, golden_results)
    print_golden_table(cfg.level, table)
    return table


def check_golden_all_levels(base_cfg: TrainConfig, golden_configs: tuple[GridPoint, ...], seeds: tuple[int, ...]) -> list[Table]:
    """Per ogni configurazione di golden_configs (una per livello) esegue il controllo finale sul golden set.
    Restituisce le tabelle dei livelli, nello stesso ordine di golden_configs."""
    tables: list[Table] = []
    for point in golden_configs:
        print(f"\n################ LIVELLO {point.grammar_level.name} ################")
        tables.append(check_golden_generalization(build_point_cfg(base_cfg, point), seeds))
    return tables


def export_golden_tables(split_mode: SplitMode, tables: list[Table]) -> None:
    """Esporta le tabelle dei livelli in un solo file Excel, con un foglio per livello.
    Il suffisso del nome e' il nome del SplitMode, ad esempio SplitMode.COMPOSITIONAL -> golden_evaluation_COMPOSITIONAL.xlsx."""
    write_excel(build_export_path(f"{GOLDEN_FILE_PREFIX}_{split_mode.name}{EXCEL_SUFFIX}"), tables)


if __name__ == "__main__":
    # la scelta delle configurazioni si fa sulla tabella composizionale di run_1, quindi si caricano i checkpoint composizionali
    golden_base_cfg = replace(TrainConfig(), split_mode=SplitMode.COMPOSITIONAL)

    golden_tables = check_golden_all_levels(base_cfg=golden_base_cfg, golden_configs=CHOSEN_CONFIGS, seeds=GRID_SEEDS)
    export_golden_tables(golden_base_cfg.split_mode, golden_tables)
