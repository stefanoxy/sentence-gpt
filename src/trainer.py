"""
Training loop, early stopping e checkpoint.

Si valuta ogni cfg.eval_every_steps step di ottimizzazione, e comunque all'ultimo step.
La train loss si misura in eval() su tutto il training set.
Un nuovo best richiede che la validation loss migliori di almeno min_delta_validation_loss.
Early stopping: scatta dopo patience_after_best valutazioni senza un nuovo best.
A fine training i pesi sono sempre ripristinati al best step.
"""
import copy
import hashlib
import math
import os
import random
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields

import torch
from torch.utils.data import DataLoader, TensorDataset

from config import TrainConfig
from encoding import EncodedBatch, EncodedSplits, Tokenizer, build_encoded_splits, tokenizer_from_sentences
from entropy import compute_corpus_entropy, compute_train_entropy
from formatting import format_duration, format_seed
from grammar import GrammarLevel, build_all_sentences
from losses import build_mean_loss
from model import SentenceGPT
from split import Splits, SplitMode, split_corpus

# una voce per valutazione: (step, train_loss, val_loss, test_loss)
# la test loss serve solo al grafico: best step ed early stopping dipendono dalla sola validation loss
History = list[tuple[int, float, float, float]]

# secondi minimi fra due stampe: se non ci sono nuovi best, ogni PROGRESS_INTERVAL_SECONDS compare la riga di avanzamento
PROGRESS_INTERVAL_SECONDS = 2
# caratteri della barra della patience, ad esempio '###.......'
PROGRESS_BAR_WIDTH = 10
# larghezza a cui si riempie la riga di avanzamento per cancellare quella precedente
# deve essere maggiore della riga piu' lunga e minore della larghezza del terminale
PROGRESS_LINE_WIDTH = 165

def find_device() -> torch.device:
    """Unico punto in cui si sceglie il device: la GPU se disponibile, altrimenti la CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class RunState:
    """Stato di un run: modello, tokenizer, configurazione, split e andamento del training.
    Alla creazione ha i pesi iniziali e la history vuota, poi train_model o load_grid_checkpoint lo completano."""
    model: SentenceGPT
    tok: Tokenizer
    device: torch.device
    cfg: TrainConfig
    splits: Splits
    # le frasi di splits codificate una volta sola, vedi encoding.build_encoded_splits
    encoded: EncodedSplits
    # una voce per valutazione, nel formato di History
    # train_loss e' misurata in eval() su tutto il training set
    history: History
    # indice in history della valutazione con la validation loss migliore (vedi best_entry)
    best_index: int

    def steps_per_epoch(self) -> int:
        """Numero di mini-batch in un'epoca, per convertire gli step in epoche. Ad esempio 2592 frasi con batch_size=32 -> 81."""
        return math.ceil(len(self.splits.train) / self.cfg.batch_size)

    def best_entry(self) -> tuple[int, float, float, float]:
        """Valutazione con la validation loss migliore, come (step, train_loss, val_loss, test_loss).
        Lo step e' quello di ottimizzazione, contato da 1."""
        return self.history[self.best_index]


def build_model(cfg: TrainConfig, vocab_size: int, context_window: int) -> SentenceGPT:
    """Unico punto in cui si costruisce il modello, sia per il training sia per il caricamento di un checkpoint."""
    return SentenceGPT(vocab_size=vocab_size, context_window=context_window, n_embd=cfg.n_embd,
                       n_heads=cfg.n_heads, n_layers=cfg.n_layers, dropout=cfg.dropout)


def prepare_data(cfg: TrainConfig) -> tuple[Tokenizer, Splits]:
    """Crea corpus, split e tokenizer partendo dalla config."""
    print(f"Building corpus with level {cfg.level.name}")
    rnd_generator = random.Random(cfg.seed)
    all_sentences = build_all_sentences(cfg.level)
    splits = split_corpus(all_sentences, cfg.val_frac, cfg.test_frac, cfg.split_mode, rnd_generator)
    tokenizer = tokenizer_from_sentences(all_sentences)

    print(f"SPLIT - test set {cfg.split_mode.label()}: {cfg.split_mode.description()}")
    print(f"CORPUS - Sentences: {len(all_sentences)} | training set: {len(splits.train)} | "
          f"validation set: {len(splits.val)} | test set: {len(splits.test)} | "
          f"golden set: {len(splits.golden)}")
    return tokenizer, splits


def build_initial_run_state(cfg: TrainConfig) -> RunState:
    """Unico punto in cui si costruisce un RunState: dati e tokenizer di cfg, modello con i pesi iniziali, history vuota.
    Lo possono completare train_model (addestrando) e load_grid_checkpoint (caricando un checkpoint)."""
    device = find_device()
    tokenizer, splits = prepare_data(cfg)
    max_len = max(len(words) for words, _ in splits.all_sentences())
    # il token <bos> viene aggiunto in testa a ogni frase in input, quindi va contato.
    # il token <eos> invece non va contato: compare solo come target da prevedere, mai come input.
    context_window = 1 + max_len
    model = build_model(cfg, tokenizer.vocab_size(), context_window).to(device)
    encoded = build_encoded_splits(splits, tokenizer, context_window, device)
    return RunState(model=model, tok=tokenizer, device=device, cfg=cfg, splits=splits, encoded=encoded, history=[],
                    best_index=-1)


# ---------------------------------------------------------------------------
# Checkpoint
# ---------------------------------------------------------------------------

# checkpoint in <root progetto>/checkpoints/
CHECKPOINT_DIR = os.path.join(os.path.dirname(__file__), "..", "checkpoints")

# sottocartella di CHECKPOINT_DIR con i checkpoint della griglia
GRID_CHECKPOINT_SUBDIR = "grid"

# chiavi di cfg_to_dict e dict_to_cfg, uguali ai nomi dei campi di TrainConfig che contengono un enum
CFG_LEVEL_KEY = "level"
CFG_SPLIT_MODE_KEY = "split_mode"


def build_checkpoint_path(cfg: TrainConfig) -> str:
    """Percorso del checkpoint di un punto della griglia, secondo il formato
    <livello>_e<n_embd>_l<n_layers>_h<n_heads>_s<seed>_split<COMPOSITIONAL|RANDOM>.pt.
    Il livello e' il nome del GrammarLevel, ad esempio G4.
    Il seed e' scritto da format_seed in esadecimale, ad esempio 0x0000cafe.
    Il suffisso e' il nome del SplitMode: SplitMode.RANDOM -> splitRANDOM, SplitMode.COMPOSITIONAL -> splitCOMPOSITIONAL.
    Ad esempio una cfg con level=G4, n_embd=32, n_layers=1, n_heads=4, seed=51966
    -> checkpoints/grid/G4_e32_l1_h4_s0x0000cafe_splitCOMPOSITIONAL.pt, oppure con split random -> G4_e32_l1_h4_s0x0000cafe_splitRANDOM.pt."""
    file_name = (f"{cfg.level.name}_e{cfg.n_embd}_l{cfg.n_layers}_h{cfg.n_heads}_s{format_seed(cfg.seed)}"
                 f"_split{cfg.split_mode.name}.pt")
    return os.path.join(CHECKPOINT_DIR, GRID_CHECKPOINT_SUBDIR, file_name)


def cfg_to_dict(cfg: TrainConfig) -> dict:
    """Dizionario dei campi di cfg, dove livello e modo di split sono scritti come nome dell'enum.
    Cosi' il file su disco non dipende dai moduli che definiscono GrammarLevel e SplitMode.
    Ad esempio level=GrammarLevel.G2 e split_mode=SplitMode.RANDOM -> {"level": "G2", "split_mode": "RANDOM", ...}."""
    cfg_dict = asdict(cfg)
    cfg_dict[CFG_LEVEL_KEY] = cfg.level.name
    cfg_dict[CFG_SPLIT_MODE_KEY] = cfg.split_mode.name
    return cfg_dict


def dict_to_cfg(cfg_dict: dict) -> TrainConfig:
    """Configurazione ricostruita da un dizionario scritto da cfg_to_dict: i nomi tornano membri degli enum.
    Ad esempio {"level": "G2", "split_mode": "RANDOM", ...} -> level=GrammarLevel.G2, split_mode=SplitMode.RANDOM."""
    restored_dict = dict(cfg_dict)
    restored_dict[CFG_LEVEL_KEY] = GrammarLevel[cfg_dict[CFG_LEVEL_KEY]]
    restored_dict[CFG_SPLIT_MODE_KEY] = SplitMode[cfg_dict[CFG_SPLIT_MODE_KEY]]
    return TrainConfig(**restored_dict)


@dataclass
class Checkpoint:
    """Contenuto di un file di checkpoint, usato solo per scrivere e leggere da disco.
    In memoria si lavora sempre con RunState: Checkpoint nasce da save_checkpoint o da read_checkpoint_from_disk
    e viene scartato appena finito di scrivere o di caricare.
    Su disco il file e' un dizionario semplice (vedi to_dict), cosi' non dipende dal nome di questa classe."""
    weights: dict[str, torch.Tensor]
    cfg: TrainConfig
    # firma di train, val, test e golden con cui e' stato addestrato il modello, vedi build_corpus_signature
    corpus_signature: str
    history: History
    best_index: int

    def to_dict(self) -> dict:
        """Dizionario da scrivere su disco, con le stesse chiavi dei campi.
        La configurazione diventa un dizionario semplice, vedi cfg_to_dict."""
        checkpoint_dict: dict = {}
        for checkpoint_field in fields(self):
            value = getattr(self, checkpoint_field.name)
            if isinstance(value, TrainConfig):
                value = cfg_to_dict(value)
            checkpoint_dict[checkpoint_field.name] = value
        return checkpoint_dict

    @classmethod
    def from_dict(cls, data: dict) -> "Checkpoint":
        """Checkpoint ricostruito da un dizionario scritto da to_dict."""
        checkpoint_args: dict = {}
        for checkpoint_field in fields(cls):
            value = data[checkpoint_field.name]
            if checkpoint_field.type is TrainConfig:
                value = dict_to_cfg(value)
            checkpoint_args[checkpoint_field.name] = value
        return cls(**checkpoint_args)


def build_corpus_signature(splits: Splits) -> str:
    """Firma (sha256) delle frasi di train, val, test e golden, nell'ordine in cui compaiono in ogni insieme.
    Cambia se si modifica la grammatica, i vocaboli, le chiavi del golden set o il modo di dividere il corpus,
    e anche se una frase passa da un insieme a un altro."""
    digest = hashlib.sha256()
    for sentences in (splits.train, splits.val, splits.test, splits.golden):
        digest.update(repr(sentences).encode("utf-8"))
    return digest.hexdigest()


def save_checkpoint(res: RunState) -> None:
    """Salva pesi, configurazione, firma del corpus e metadati.
    Il percorso e' quello della configurazione di res, vedi build_checkpoint_path.
    L'architettura non si salva a parte: load_grid_checkpoint la ricostruisce dalla configurazione con build_model."""
    path = build_checkpoint_path(res.cfg)
    checkpoint = Checkpoint(weights=res.model.state_dict(), cfg=res.cfg,
                            corpus_signature=build_corpus_signature(res.splits), history=res.history,
                            best_index=res.best_index)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(checkpoint.to_dict(), path)
    print(f"checkpoint salvato in {os.path.basename(path)}")


def read_checkpoint_from_disk(path: str) -> Checkpoint:
    """Checkpoint letto da disco, senza costruire corpus ne' modello.
    Per ottenere un RunState pronto all'uso si usa load_grid_checkpoint.
    Solleva FileNotFoundError se il checkpoint non esiste.
    Solleva ValueError se il file non ha tutte le chiavi dei campi di Checkpoint, perche' scritto da una versione precedente."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"checkpoint mancante: {os.path.basename(path)}, eseguire prima un training.")
    data = torch.load(path, map_location=find_device(), weights_only=False)
    # le chiavi attese sono i nomi dei campi di Checkpoint, che to_dict scrive con gli stessi nomi
    missing_keys: list[str] = []
    for checkpoint_field in fields(Checkpoint):
        if checkpoint_field.name not in data:
            missing_keys.append(checkpoint_field.name)
    if missing_keys:
        raise ValueError(f"checkpoint {os.path.basename(path)} in formato vecchio, mancano le chiavi {missing_keys}: "
                         "il checkpoint va rigenerato.")
    checkpoint = Checkpoint.from_dict(data)
    # una voce della history ha 4 valori (step, train_loss, val_loss, test_loss)
    # un numero diverso di valori indica un formato non supportato
    for entry in checkpoint.history:
        if len(entry) != 4:
            raise ValueError(f"checkpoint {os.path.basename(path)} in formato vecchio, la history ha voci di {len(entry)} valori "
                             "invece di 4: il checkpoint va rigenerato.")
    return checkpoint


def build_run_state_from_checkpoint(checkpoint: Checkpoint, checkpoint_name: str) -> RunState:
    """RunState con i pesi e i metadati di un checkpoint gia' letto, e corpus, split e tokenizer ricostruiti dalla sua configurazione.
    Il nome del checkpoint serve solo ai messaggi d'errore.
    Solleva ValueError se corpus e split ricostruiti non coincidono con quelli del training."""
    res = build_initial_run_state(checkpoint.cfg)
    # corpus e split vengono dalla grammatica attuale, mentre i pesi vengono dal training.
    # se la grammatica o le chiavi del golden set sono cambiate dopo il training, gli split non sono piu' quelli del training.
    # in quel caso il golden set attuale potrebbe essere stato visto in training.
    # il confronto fra le firme rivela qualsiasi modifica.
    if build_corpus_signature(res.splits) != checkpoint.corpus_signature:
        raise ValueError(f"corpus e split di {checkpoint_name} non coincidono con la grammatica attuale, "
                         "che risulta cambiata dopo il training. Il checkpoint va rigenerato.")
    res.model.load_state_dict(checkpoint.weights)
    res.model.eval()
    res.history = checkpoint.history
    res.best_index = checkpoint.best_index
    return res


def load_grid_checkpoint(cfg: TrainConfig) -> RunState:
    """Ricarica il checkpoint del punto della griglia indicato da cfg, stampandone il percorso prima del caricamento.
    Solleva FileNotFoundError se il checkpoint non esiste.
    Solleva ValueError se il checkpoint e' in un formato vecchio.
    Solleva RuntimeError se il checkpoint e' stato addestrato con una configurazione diversa da cfg.
    Solleva ValueError se corpus e split ricostruiti non coincidono con quelli del training."""
    path = build_checkpoint_path(cfg)
    checkpoint_name = os.path.basename(path)
    print(f"checkpoint: {checkpoint_name}")
    checkpoint = read_checkpoint_from_disk(path)
    # il nome del file identifica solo livello, layer, head, embd, seed e modo di split:
    # gli altri iperparametri (dropout, weight decay, ...) si verificano confrontando l'intera configurazione
    if checkpoint.cfg != cfg:
        raise RuntimeError(f"il checkpoint {checkpoint_name} e' stato addestrato con una configurazione diversa: "
                           f"salvata {checkpoint.cfg}, richiesta {cfg}.")
    return build_run_state_from_checkpoint(checkpoint, checkpoint_name)


# ---------------------------------------------------------------------------
# Early stopping
# ---------------------------------------------------------------------------

def count_evals_since_best(history: History, best_index: int) -> int:
    """Numero di valutazioni successive al best. Ad esempio con best alla valutazione 10 e 13 valutazioni fatte
    (indici 0..12) il risultato e' 2."""
    return len(history) - 1 - best_index


def should_stop(history: History, best_index: int, patience: int) -> bool:
    """Early stopping: True se dal best sono passate almeno patience valutazioni senza un nuovo best.
    Ad esempio con patience=15 e best alla valutazione 10, il training si ferma alla valutazione 25."""
    return count_evals_since_best(history, best_index) >= patience


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def eval_mode_loss(model: SentenceGPT, batch: EncodedBatch) -> float:
    """Cross-entropy media sui target che non sono padding, in eval() (senza dropout) e senza gradienti."""
    model.eval()
    with torch.no_grad():
        loss = build_mean_loss(model(batch.x), batch.y)
    return loss.item()


def iter_batches(loader: DataLoader, n_epochs: int) -> Iterator[tuple[int, torch.Tensor, torch.Tensor]]:
    """Mini-batch di n_epochs epoche consecutive, ciascuno con il numero della sua epoca."""
    for epoch in range(n_epochs):
        for xb, yb in loader:
            yield epoch, xb, yb


def is_evaluation_step(step: int, eval_every_steps: int, total_steps: int) -> bool:
    """True se a questo step si valuta il modello: ogni eval_every_steps step, e comunque all'ultimo step del training.
    Ad esempio con eval_every_steps=300 e total_steps=1000 si valuta agli step 300, 600, 900 e 1000."""
    return step % eval_every_steps == 0 or step == total_steps


def count_steps_to_next_evaluation(step: int, eval_every_steps: int, total_steps: int) -> int:
    """Step che mancano alla prossima valutazione (vedi is_evaluation_step), 0 se si valuta proprio a questo step.
    Ad esempio con eval_every_steps=300 e total_steps=1000: allo step 175 ne mancano 125, allo step 300 zero,
    allo step 950 ne mancano 50 (l'ultima valutazione e' allo step 1000)."""
    next_multiple = math.ceil(step / eval_every_steps) * eval_every_steps
    next_evaluation_step = min(next_multiple, total_steps)
    return next_evaluation_step - step


def is_printed_evaluation(res: RunState, total_steps: int, is_new_best: bool) -> bool:
    """True se l'ultima valutazione di res.history va stampata per intero: la prima, l'ultima o un nuovo best."""
    step = res.history[-1][0]
    is_first = len(res.history) == 1
    is_last = step == total_steps
    return is_first or is_last or is_new_best


def clear_progress_line() -> None:
    """Cancella la riga di avanzamento, che non termina con un a capo: va chiamata prima di ogni altra stampa.
    Senza una riga di avanzamento a schermo non ha effetti visibili."""
    print("\r" + " " * PROGRESS_LINE_WIDTH + "\r", end="", flush=True)


def build_progress_bar(filled: int, total: int) -> str:
    """Barra di PROGRESS_BAR_WIDTH caratteri con la parte riempita proporzionale a filled/total.
    Ad esempio con filled=15, total=50 e larghezza 10 il risultato e' '###.......'."""
    n_filled = round(PROGRESS_BAR_WIDTH * filled / total)
    n_empty = PROGRESS_BAR_WIDTH - n_filled
    return "#" * n_filled + "." * n_empty


def print_evaluation(res: RunState, epoch: int, total_steps: int, is_new_best: bool) -> None:
    """Stampa per intero l'ultima valutazione di res.history, su una riga propria.
    Step e loss sono quelli dell'ultima voce di res.history, best step e best validation loss quelli di res.best_entry()."""
    clear_progress_line()
    step, train_loss, val_loss, test_loss = res.history[-1]
    best_step, _best_train_loss, best_val_loss, _best_test_loss = res.best_entry()
    best_marker = " | * nuovo best" if is_new_best else ""
    print(f"Step {step:5d}/{total_steps} (epoch {epoch}/{res.cfg.n_epochs}) | train_loss {train_loss:.4f} | "
          f"validation_loss {val_loss:.4f} | test_loss {test_loss:.4f} | best step {best_step} ({best_val_loss:.4f})"
          f"{best_marker}")


def print_progress(res: RunState, epoch: int, step: int, total_steps: int) -> None:
    """Stampa su una riga che si sovrascrive (a capo con \\r, senza newline) lo stato del training allo step corrente.
    Lo step e' quello corrente, le loss sono quelle dell'ultima valutazione di res.history (che puo' risalire a
    meno di cfg.eval_every_steps step fa). Richiede res.history non vuota.
    Serve quando non c'e' un nuovo best: mostra quanti step e valutazioni sono passati dall'ultimo best,
    e quanto manca all'early stopping.
    La validation loss puo' essere migliorata nel frattempo, ma non di almeno min_delta_validation_loss.
    Ad esempio: 'last best 600 steps ago, patience 5/50 [#.........]'."""
    cfg = res.cfg
    _last_step, train_loss, val_loss, _test_loss = res.history[-1]
    best_step, _best_train_loss, best_val_loss, _best_test_loss = res.best_entry()
    evals_since_best = count_evals_since_best(res.history, res.best_index)
    steps_since_best = step - best_step
    bar = build_progress_bar(evals_since_best, cfg.patience_after_best)
    # le loss e la distanza dal nuovo best sono ferme fino alla prossima valutazione: questo valore dice quando cambiano
    steps_to_next_evaluation = count_steps_to_next_evaluation(step, cfg.eval_every_steps, total_steps)
    text = (f"Step {step:5d}/{total_steps} (epoch {epoch}/{cfg.n_epochs}) | train_loss {train_loss:.4f} | validation_loss {val_loss:.4f} "
            f"(next eval in {steps_to_next_evaluation:3d} steps, "
            f"last best {steps_since_best} steps ago), "
            f"patience {evals_since_best}/{cfg.patience_after_best} [{bar}]")
    print("\r" + text.ljust(PROGRESS_LINE_WIDTH), end="", flush=True)


def restore_best_weights(res: RunState, best_state: dict[str, torch.Tensor] | None) -> None:
    """Carica in res.model i pesi del best step, salvati in best_state.
    Solleva RuntimeError se best_state e' None, cioe' se il training non ha mai trovato un best."""
    # senza un nuovo best non esiste uno stato da ripristinare.
    # succede se non c'e' nessuna valutazione, oppure se la validation loss e' nan gia' alla prima.
    if best_state is None:
        raise RuntimeError(f"nessun best step: valutazioni eseguite {len(res.history)}, "
                           f"history {res.history[:1]}, n_epochs {res.cfg.n_epochs}, eval_every_steps {res.cfg.eval_every_steps}")
    res.model.load_state_dict(best_state)
    best_step, _best_train_loss, best_val_loss, _best_test_loss = res.best_entry()
    print(f"pesi ripristinati al best step (step {best_step}, val loss {best_val_loss:.4f})")


def train_model(cfg: TrainConfig) -> RunState:
    """Addestra un modello e lo restituisce con i pesi del best step (vedi should_stop). Non salva nulla."""
    torch.manual_seed(cfg.seed)
    res = build_initial_run_state(cfg)
    model = res.model
    device = res.device
    tokenizer = res.tok
    splits = res.splits
    context_window = model.context_window

    # il training set e il validation set sono gia' codificati in res.encoded, prima del loop sulle epoche.
    # train_loader rimescola gli esempi a ogni epoca e li divide in mini-batch.
    train_batch = res.encoded.train
    train_loader = DataLoader(TensorDataset(train_batch.x, train_batch.y), batch_size=cfg.batch_size, shuffle=True)
    total_steps = cfg.n_epochs * res.steps_per_epoch()

    val_batch = res.encoded.val
    # il test set non guida mai l'early stopping: la sua loss si registra a ogni valutazione solo per il grafico
    test_batch = res.encoded.test

    model.print_parameter_counts(verbose=False)
    corpus_entropy = compute_corpus_entropy(cfg.level, tokenizer, context_window, device)
    train_entropy = compute_train_entropy(splits.train, train_batch, tokenizer)
    print(f"entropia grammatica {cfg.level.name}: intero corpus {corpus_entropy:.4f} | "
          f"training set {train_entropy:.4f}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    best_state = None          # copia dei pesi con la validation loss migliore
    best_val_loss = float("inf")
    step = 0

    t0 = time.perf_counter()
    last_print_time = t0
    for epoch, xb, yb in iter_batches(train_loader, cfg.n_epochs):
        # la valutazione mette il modello in eval(): si torna in train() prima di ogni step
        model.train()
        loss = build_mean_loss(model(xb), yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        step += 1

        # la riga di avanzamento si controlla a ogni step, non solo alle valutazioni:
        # cosi' compare davvero ogni PROGRESS_INTERVAL_SECONDS anche se fra due valutazioni passa piu' tempo.
        # prima della prima valutazione la history e' vuota e non c'e' nulla da mostrare.
        now = time.perf_counter()
        if len(res.history) > 0 and now - last_print_time >= PROGRESS_INTERVAL_SECONDS:
            print_progress(res, epoch, step, total_steps)
            last_print_time = now

        if not is_evaluation_step(step, cfg.eval_every_steps, total_steps):
            continue

        train_loss = eval_mode_loss(model, train_batch)
        val_loss = eval_mode_loss(model, val_batch)
        test_loss = eval_mode_loss(model, test_batch)
        # un nuovo best richiede un miglioramento di almeno min_delta_validation_loss:
        # il best step e il conteggio della patience usano cosi' la stessa soglia
        is_new_best = val_loss < best_val_loss - cfg.min_delta_validation_loss
        if is_new_best:
            res.best_index = len(res.history)
            best_state = copy.deepcopy(model.state_dict())
        res.history.append((step, train_loss, val_loss, test_loss))
        best_step, _best_train_loss, best_val_loss, _best_test_loss = res.best_entry()

        if is_printed_evaluation(res, total_steps, is_new_best):
            print_evaluation(res, epoch, total_steps, is_new_best)
            last_print_time = time.perf_counter()

        if should_stop(res.history, res.best_index, cfg.patience_after_best):
            clear_progress_line()
            print(f"early stopping allo step {step} (epoch {epoch}/{cfg.n_epochs}): nessun miglioramento oltre "
                  f"{cfg.min_delta_validation_loss} da {count_evals_since_best(res.history, res.best_index)} valutazioni "
                  f"(best: step {best_step}, val_loss {best_val_loss:.4f})")
            break
    training_seconds = time.perf_counter() - t0
    print(f"training completato in {format_duration(training_seconds)}")

    restore_best_weights(res, best_state)

    model.eval()
    return res


def load_or_train(cfg: TrainConfig) -> RunState:
    """Carica il checkpoint di cfg (vedi build_checkpoint_path) se esiste, e' in formato corrente,
    e' stato addestrato con la stessa esatta cfg e con la grammatica attuale.
    Altrimenti addestra e lo (ri)scrive."""
    checkpoint_path = build_checkpoint_path(cfg)
    if os.path.exists(checkpoint_path):
        checkpoint_name = os.path.basename(checkpoint_path)
        try:
            # un ValueError puo' venire dalla lettura (checkpoint in formato vecchio)
            # oppure dalla ricostruzione (corpus e split diversi dalla grammatica attuale).
            # in entrambi i casi il checkpoint non e' piu' utilizzabile e va riaddestrato.
            checkpoint = read_checkpoint_from_disk(checkpoint_path)
            # la configurazione si confronta prima di ricostruire corpus e modello, che servono solo se coincide
            if checkpoint.cfg == cfg:
                res = build_run_state_from_checkpoint(checkpoint, checkpoint_name)
                print(f"checkpoint {checkpoint_name} gia' presente, training saltato.")
                return res
            print(f"ATTENZIONE: il checkpoint {checkpoint_name} e' stato addestrato con una configurazione diversa")
        except ValueError as error:
            print(f"ATTENZIONE: {error}")
        print("il checkpoint viene ora riaddestrato e sovrascritto.")

    res = train_model(cfg)
    save_checkpoint(res)
    return res
