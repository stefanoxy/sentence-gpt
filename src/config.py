"""
Configurazione di dati, modello e ottimizzazione, seed della griglia di run_1_grid_search e configurazioni scelte per livello.

TrainConfig ha un valore di default per ogni campo.
Ogni script costruisce la propria configurazione nel blocco __main__ con
dataclasses.replace(TrainConfig(), ...), indicando solo i campi che cambiano.
La configurazione completa finisce nel checkpoint.
Il training e' uno solo: validation set ed early stopping sono sempre attivi.

GridPoint descrive il modello di un punto della griglia, e build_point_cfg lo traduce in una TrainConfig.
CHOSEN_CONFIGS e' l'elenco delle configurazioni usate dagli script run_2_*, una per livello.
Da G1 a G4 sono quelle scelte con la regola di run_1, mentre G0 e' il controllo negativo.
"""
from dataclasses import dataclass, replace

from grammar import GrammarLevel
from split import SplitMode


@dataclass
class TrainConfig:
    # ---- dati ------------------------------------------------------------
    level: GrammarLevel = GrammarLevel.G2     # vedi i livelli in grammar.py
    # frazione delle frasi del training tolte a caso e usate come validation set (vedi split.py)
    # deve essere > 0: l'early stopping guarda la validation loss
    val_frac: float = 0.10
    # frazione tenuta fuori come test set, calcolata escludendo il golden set
    # con SplitMode.COMPOSITIONAL e' una frazione delle chiavi (soggetto, verbo)
    # con SplitMode.RANDOM e' una frazione delle frasi
    # la test loss si registra a ogni valutazione solo per il grafico, non influenza l'early stopping
    test_frac: float = 0.20
    # modo di split del singolo modello, che run_1_grid_search imposta in base a GRID_SPLIT_MODES
    # SplitMode.COMPOSITIONAL: il test set toglie intere combinazioni (soggetto, verbo), mai viste nel training (held-out composizionale)
    # SplitMode.RANDOM: il test set e' fatto di frasi a caso, quindi le sue combinazioni compaiono anche nel training
    # il golden set resta sempre composizionale, in entrambi i casi
    split_mode: SplitMode = SplitMode.COMPOSITIONAL

    # ---- modello ---------------------------------------------------------
    n_embd: int = 32
    n_heads: int = 4
    n_layers: int = 1
    dropout: float = 0.15

    # ---- ottimizzazione --------------------------------------------------
    n_epochs: int = 20000
    batch_size: int = 32
    lr: float = 1e-3
    # viene usato AdamW come optimizer. Se weight_decay = 0, equivale ad usare Adam
    weight_decay: float = 0.02
    seed: int = 0

    # ---- valutazione durante il training --------------------------------
    # Si valuta per step e non per epoca per avere un andamento piu' preciso
    eval_every_steps: int = 300        # ogni quanti step di ottimizzazione si valuta il modello

    # ---- early stopping e checkpoint -------------------------------------
    # il training si ferma quando dall'ultimo best sono passate patience_after_best valutazioni (vedi trainer.should_stop)
    # un nuovo best azzera il conteggio
    # la patience si conta in valutazioni consecutive, non in epoche
    # ad esempio con eval_every_steps=100 e patience=20 il training si ferma 2000 step dopo l'ultimo best
    patience_after_best: int = 50
    # un nuovo best richiede che la validation loss scenda sotto il best precedente di almeno questo valore
    # un miglioramento piu' piccolo non e' un nuovo best e non azzera la patience
    # ad esempio con best 1.2600 e min_delta 0.001 serve una validation loss inferiore a 1.2590
    min_delta_validation_loss: float = 1e-3


@dataclass(frozen=True, kw_only=True)
class GridPoint:
    """Configurazione di un modello della griglia, senza seed e senza modo di split.
    Ad esempio GridPoint(grammar_level=GrammarLevel.G4, n_embd=32, n_layers=1, n_heads=2).
    I campi si passano solo per nome, cosi' i tre interi non si possono scambiare."""
    grammar_level: GrammarLevel
    n_embd: int
    n_layers: int
    n_heads: int


def build_point_cfg(base_cfg: TrainConfig, point: GridPoint) -> TrainConfig:
    """Configurazione di training del punto point: livello, n_layers, n_heads e n_embd vengono da point, il resto da base_cfg.
    Il seed e il modo di split restano quelli di base_cfg: chi serve un seed o uno split diversi li sostituisce dopo."""
    return replace(base_cfg, level=point.grammar_level, n_layers=point.n_layers,
                   n_heads=point.n_heads, n_embd=point.n_embd)


# ---- configurazioni scelte con la regola di selezione di run_1_grid_search (foglio selected di grid_COMPOSITIONAL.xlsx), una per livello
# G0 non ha dipendenze da imparare, quindi nessuna configurazione rispetta il vincolo e run_1 non ne sceglie nessuna.
# G0 compare comunque come controllo negativo, con la stessa configurazione degli altri livelli.
# gli script run_2_* lo valutano, ma G0 non deve superare il golden set.
CHOSEN_CONFIGS = (
    GridPoint(grammar_level=GrammarLevel.G0, n_embd=16, n_layers=1, n_heads=2),
    GridPoint(grammar_level=GrammarLevel.G1, n_embd=16, n_layers=1, n_heads=2),
    GridPoint(grammar_level=GrammarLevel.G2, n_embd=16, n_layers=1, n_heads=2),
    GridPoint(grammar_level=GrammarLevel.G3, n_embd=16, n_layers=1, n_heads=2),
    GridPoint(grammar_level=GrammarLevel.G4, n_embd=16, n_layers=1, n_heads=2)
)

# ---- seed della griglia di training
GRID_SEEDS = (0x00000000, 0xAA00AA00, 0x00BB00BB, 0xBEEF0000, 0xCAFE0000, 0xDEADBEEF, 0xFEEDBABE, 0xF00DF00D)
