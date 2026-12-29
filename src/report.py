"""
Stampa di tabelle, formattazione dei numeri, grafico delle loss e grafico di confronto dell'ablazione, usati dagli script che producono tabelle.
"""
import os
import statistics
from dataclasses import dataclass

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.axes import Axes

from formatting import format_seed
from trainer import RunState

# grafico di confronto fra modello intatto e modello con le head ablate
COMPARISON_FIGURE_SIZE = (11, 4.5)
COMPARISON_DPI = 150
COMPARISON_BAR_WIDTH = 0.36
# distanza del centro di ogni barra dal centro del suo livello: lascia un piccolo spazio fra le due barre
COMPARISON_BAR_OFFSET = 0.19
COMPARISON_ERROR_BAR_CAP_SIZE = 3
# il limite superiore lascia spazio alle barre di errore sopra 1.0
COMPARISON_Y_LIMIT = 1.12
INTACT_COLOR = "#257ddf"
ABLATED_COLOR = "#f47230"


@dataclass
class ComparisonPanel:
    """Una metrica del grafico di confronto, con i valori di ogni seed.
    intact e ablated hanno una lista per livello, nell'ordine di level_names, e ogni lista ha un valore per seed.
    Ad esempio con level_names=["G1", "G2"] e due seed, ablated=[[1.0, 1.0], [0.45, 0.52]]."""
    title: str
    level_names: list[str]
    intact: list[list[float]]
    ablated: list[list[float]]
    # valore di riferimento della metrica, disegnato come linea orizzontale
    reference: float


def format_table_row(cells: tuple[str, ...], widths: list[int]) -> str:
    """Una riga di tabella: ogni cella e' riempita fino alla larghezza della sua colonna.
    La prima colonna e' allineata a sinistra, le altre a destra.
    Ad esempio (("G0", "12"), [3, 3]) -> "G0  |  12"."""
    aligned_cells: list[str] = []
    for i, cell in enumerate(cells):
        if i == 0:
            aligned_cells.append(cell.ljust(widths[i]))
        else:
            aligned_cells.append(cell.rjust(widths[i]))
    return " | ".join(aligned_cells)


def print_table(header: tuple[str, ...], rows: list[tuple[str, ...]]) -> None:
    """Stampa una tabella con colonne larghe quanto la cella piu' lunga, vedi format_table_row per l'allineamento."""
    widths: list[int] = []
    for column in zip(header, *rows):
        width = 0
        for cell in column:
            width = max(width, len(cell))
        widths.append(width)

    print(format_table_row(header, widths))
    print("-+-".join("-" * w for w in widths))
    for row in rows:
        print(format_table_row(row, widths))


def format_mean_std(values: list[float], signed: bool, decimals: int) -> str:
    """Media +/- deviazione standard campionaria, con decimals cifre decimali.
    Ad esempio con decimals=4, [0.9, 1.0] -> "0.9500 +/- 0.0707", e con decimals=2 -> "0.95 +/- 0.07".
    Con signed=True la media ha il segno."""
    mean = statistics.mean(values)
    mean_text = f"{mean:+.{decimals}f}" if signed else f"{mean:.{decimals}f}"
    # con un solo valore la deviazione standard non e' definita
    if len(values) < 2:
        return mean_text
    return f"{mean_text} +/- {statistics.stdev(values):.{decimals}f}"


def format_min_max(values: list[float], decimals: int) -> str:
    """Minimo e massimo dei valori, con decimals cifre decimali.
    Ad esempio con decimals=1, [2.5, 107.0, 40.0] -> "2.5 - 107.0", e con decimals=4 -> "2.5000 - 107.0000".
    Con un solo valore si stampa quel valore, perche' minimo e massimo coincidono."""
    min_text = f"{min(values):.{decimals}f}"
    if len(values) < 2:
        return min_text
    return f"{min_text} - {max(values):.{decimals}f}"


def loss_plot_path(checkpoint_path: str) -> str:
    """Percorso del grafico delle loss di un checkpoint, nella stessa cartella.
    Ad esempio checkpoints/grid/G4_e32_l1_h4_s0x0000cafe_splitCOMPOSITIONAL.pt -> checkpoints/grid/G4_e32_l1_h4_s0x0000cafe_splitCOMPOSITIONAL_loss.png."""
    base_path, _extension = os.path.splitext(checkpoint_path)
    return base_path + "_loss.png"


def is_loss_plot_up_to_date(checkpoint_path: str) -> bool:
    """True se il grafico delle loss del checkpoint esiste ed e' stato scritto dopo il checkpoint.
    Un grafico piu' vecchio del checkpoint appartiene a un training precedente, poi sovrascritto, e va rigenerato."""
    plot_path = loss_plot_path(checkpoint_path)
    if not os.path.exists(plot_path):
        return False
    return os.path.getmtime(plot_path) >= os.path.getmtime(checkpoint_path)


def plot_history(res: RunState, out_path: str, train_entropy: float, test_entropy: float, corpus_entropy: float) -> None:
    """Salva il grafico di train, validation e test loss con il best step marcato.
    train_entropy e' l'entropia del training set di res (vedi entropy.compute_train_entropy), disegnata come pavimento della train loss.
    test_entropy e' l'entropia della grammatica sulle frasi del test set di res (vedi entropy.grammar_entropy), disegnata come riferimento della test loss.
    Non e' un pavimento: la distribuzione e' quella del corpus intero, e un modello puo' scendere sotto memorizzando.
    corpus_entropy e' l'entropia della grammatica sull'intero corpus del livello (vedi entropy.compute_corpus_entropy), disegnata come riferimento.
    La test loss non guida l'early stopping: il best step e' quello della validation loss."""
    steps, train_losses, val_losses, test_losses = zip(*res.history)
    cfg = res.cfg
    split_name = f"test {cfg.split_mode.label()}"
    fig, ax_loss = plt.subplots(figsize=(7, 4.5))
    ax_loss.plot(steps, train_losses, label="train loss")
    ax_loss.plot(steps, val_losses, label="validation loss")
    test_line, = ax_loss.plot(steps, test_losses, label="test loss")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.set_title(f"{cfg.level.name} layers:{cfg.n_layers} heads:{cfg.n_heads} embd:{cfg.n_embd} seed:{format_seed(cfg.seed)}\n"
                      f"Train vs validation vs test ({split_name}, {res.steps_per_epoch()} step per epoca)")
    # pavimento della train loss: il modello impara solo dalle frasi del training set
    ax_loss.axhline(train_entropy, color="green", linestyle="--", label=f"train entropy ({train_entropy:.2f})")
    current_ticks = list(ax_loss.get_yticks())
    current_ticks.append(train_entropy)
    # proprieta' del livello, uguale per ogni seed: le curve possono attraversarla
    ax_loss.axhline(corpus_entropy, color="grey", linestyle=":", label=f"corpus entropy ({corpus_entropy:.2f})")
    current_ticks.append(corpus_entropy)
    # riferimento della test loss, non un pavimento: la test loss puo' scendere sotto
    # stesso colore della curva, perche' i test set dei due split contengono frasi diverse
    ax_loss.axhline(test_entropy, color=test_line.get_color(), linestyle="--", alpha=0.6,
                    label=f"test entropy ({test_entropy:.2f})")
    current_ticks.append(test_entropy)
    ax_loss.set_yticks(current_ticks)

    ax_loss.tick_params(axis="x", labelsize=8)
    ax_loss.tick_params(axis="y", labelsize=8)
    formatter = ticker.FuncFormatter(lambda x, pos: f"{x:.2f}")
    ax_loss.yaxis.set_major_formatter(formatter)

    best_step, _best_train_loss, _best_val_loss, _best_test_loss = res.best_entry()
    # lo step e' contato da 1, quindi dividendo per gli step di un'epoca si ottiene l'epoca (frazionaria) del best step
    best_epoch = best_step / res.steps_per_epoch()
    ax_loss.axvline(best_step, color="grey", linestyle="-.", label=f"best step {best_step} (epoch {best_epoch:.1f})")
    ax_loss.legend()


    fig.tight_layout()

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path)
    print(f"grafico salvato in {out_path}")
    plt.close(fig)


def format_decimal_comma(value: float, decimals: int) -> str:
    """Numero con la virgola decimale, per i testi dei grafici. Ad esempio (0.3333, 2) -> "0,33"."""
    return f"{value:.{decimals}f}".replace(".", ",")


def draw_comparison_bars(ax: Axes, values_by_level: list[list[float]], offset: float, color: str, label: str) -> None:
    """Disegna una serie di barre, una per livello: altezza = media sui seed, barra di errore = deviazione standard campionaria.
    offset sposta le barre rispetto al centro del livello, per affiancare due serie."""
    positions: list[float] = []
    means: list[float] = []
    stds: list[float] = []
    for level_index, values in enumerate(values_by_level):
        positions.append(level_index + offset)
        means.append(statistics.mean(values))
        # con un solo valore la deviazione standard non e' definita
        if len(values) < 2:
            stds.append(0.0)
        else:
            stds.append(statistics.stdev(values))
    ax.bar(positions, means, COMPARISON_BAR_WIDTH, yerr=stds, color=color, label=label,
           capsize=COMPARISON_ERROR_BAR_CAP_SIZE, zorder=2)


def draw_comparison_panel(ax: Axes, panel: ComparisonPanel) -> None:
    """Disegna un pannello: per ogni livello la barra del modello intatto e quella con tutte le head ablate, piu' la linea di riferimento."""
    draw_comparison_bars(ax, panel.intact, -COMPARISON_BAR_OFFSET, INTACT_COLOR, "modello intatto")
    draw_comparison_bars(ax, panel.ablated, COMPARISON_BAR_OFFSET, ABLATED_COLOR, "tutte le head ablate")
    ax.axhline(panel.reference, color="dimgrey", linestyle="--", linewidth=1.2, zorder=3)
    # il testo sta sopra la linea, a sinistra: la coordinata x e' una frazione della larghezza del pannello
    ax.annotate(format_decimal_comma(panel.reference, 2), xy=(0.02, panel.reference), xycoords=("axes fraction", "data"),
                xytext=(0, 4), textcoords="offset points", color="dimgrey", fontsize=9)
    ax.set_title(panel.title)
    ax.set_xticks(range(len(panel.level_names)), panel.level_names)
    ax.set_ylim(0, COMPARISON_Y_LIMIT)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, pos: format_decimal_comma(y, 1)))
    ax.grid(axis="y", color="gainsboro", zorder=0)
    ax.spines[["top", "right"]].set_visible(False)


def plot_ablation_comparison(panels: list[ComparisonPanel], y_label: str, out_path: str) -> None:
    """Salva il grafico di confronto fra modello intatto e tutte le head ablate, un pannello per metrica, affiancati."""
    fig, axes = plt.subplots(1, len(panels), figsize=COMPARISON_FIGURE_SIZE, sharey=True, squeeze=False)
    for ax, panel in zip(axes[0], panels):
        draw_comparison_panel(ax, panel)
    axes[0][0].set_ylabel(y_label)
    # la legenda e' la stessa per tutti i pannelli: si prende dal primo
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False)
    # la parte alta della figura resta libera per la legenda
    fig.tight_layout(rect=(0, 0, 1, 0.94))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=COMPARISON_DPI)
    print(f"grafico salvato in {out_path}")
    plt.close(fig)
