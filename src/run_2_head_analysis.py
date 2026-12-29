"""
Analisi delle head dai checkpoint di run_1: ablazione (causale) e peso dell'attenzione (descrittiva).

Ablazione totale: azzera tutte le head e misura quanto il compito richiede comunicazione fra token.
Analisi per head, una riga per head con le due letture affiancate:
  - causale: quanto calano accordo e selezione azzerando solo quella head;
  - descrittiva: quanta attenzione la head mette sul token che porta la dipendenza,
    cioe' sul soggetto quando il target e' il verbo (accordo)
    e sul verbo quando il target e' l'head-noun del complemento (selezione).

Profilo posizionale, una riga per (livello, seed, head, gruppo), in una sola tabella per tutti i livelli:
  - peso medio dell'attenzione su ogni posizione sorgente, quando il target e' il verbo;
  - un gruppo riunisce le frasi con la stessa lunghezza del prefisso e lo stesso numero di avverbi interposti;
  - serve a capire se una head segue il soggetto quando il prefisso lo sposta, o resta su una posizione fissa.

Tutte le misure sono sul test set: le coppie (soggetto, verbo) non sono mai state viste,
quindi il calo di accordo e selezione misura l'uso della regola e non delle frasi memorizzate.

La configurazione di ogni livello si legge da CHOSEN_CONFIGS in config.py, e i seed sono tutti quelli di GRID_SEEDS.
Le tabelle stampate si esportano anche in checkpoints/head_analysis_COMPOSITIONAL.xlsx,
con un foglio per livello (ad esempio G2_heads), un foglio total_ablation e un foglio positions.
L'ablazione totale si disegna anche in checkpoints/head_analysis_COMPOSITIONAL_comparison.png.

    python run_2_head_analysis.py
"""
import time
from dataclasses import dataclass, replace

import torch

from config import CHOSEN_CONFIGS, GRID_SEEDS, GridPoint, TrainConfig, build_point_cfg
from encoding import input_roles
from export import EXCEL_SUFFIX, Table, build_export_path, write_excel
from formatting import format_duration, format_seed
from grammar import OBJECTS, GrammarLevel, Role
from metrics import Metrics, build_head_noun_id_to_verb_class, evaluate, head_noun_target_mask
from model import HeadId, ablate
from report import ComparisonPanel, format_mean_std, plot_ablation_comparison, print_table
from split import SplitMode
from trainer import RunState, load_grid_checkpoint

# prima parte del nome dei file esportati (Excel e grafico), seguita dal modo di split
HEAD_ANALYSIS_FILE_PREFIX = "head_analysis"
# suffisso del nome del foglio delle head di un livello, dopo il nome del livello
HEAD_SHEET_SUFFIX = "_heads"
# nome del foglio dell'ablazione totale
TOTAL_ABLATION_TABLE_NAME = "total_ablation"
# nome del foglio del profilo posizionale, unico per tutti i livelli
POSITION_TABLE_NAME = "positions"
# parte finale del nome del grafico dell'ablazione totale, dopo il modo di split
COMPARISON_PLOT_SUFFIX = "_comparison.png"
# accordo di un modello che non vede il soggetto: sceglie a caso fra le due forme del verbo
AGREEMENT_CHANCE_LEVEL = 0.5


@dataclass
class PositionProfile:
    """Profilo posizionale di una head su un gruppo di query in cui il target e' il verbo.
    Il gruppo riunisce le frasi con la stessa lunghezza del prefisso e lo stesso numero di avverbi interposti.
    Dentro un gruppo la query sta sempre nella stessa posizione, quindi i pesi si mediano posizione per posizione."""
    prefix_length: int
    adverb_count: int
    query_count: int
    # peso medio su ogni posizione sorgente visibile dalla query, dalla posizione 0 (<bos>) alla query compresa
    # la posizione della query e' quindi len(weights) - 1
    # ad esempio a G1 [0.20, 0.15, 0.65]: la query e' in posizione 2 e il 65% dell'attenzione va su se stessa
    weights: list[float]


@dataclass
class HeadResult:
    """Una head di un modello: variazione delle metriche con la sola head ablata, pesi dell'attenzione sulle due dipendenze
    e profilo posizionale per gruppo."""
    # accordo con la sola head ablata meno accordo del modello intatto
    d_agreement: float
    # selezione con la sola head ablata meno selezione del modello intatto
    d_selection: float
    # peso medio dell'attenzione sul soggetto, quando il target e' il verbo
    subject_attention_weight_for_verb: float
    # peso medio dell'attenzione sul verbo, quando il target e' l'head-noun del complemento
    verb_attention_weight_for_object: float
    # un profilo per ogni gruppo (lunghezza del prefisso, numero di avverbi) presente nel test set
    position_profiles: list[PositionProfile]


@dataclass
class ModelAnalysis:
    """Analisi di un modello (un seed): modello intatto, tutte le head ablate, ogni singola head."""
    seed: int
    fit: Metrics
    all_ablated: Metrics
    heads: dict[HeadId, HeadResult]


@dataclass
class LevelAnalysis:
    """Le analisi di tutti i seed di una configurazione (un livello, con i suoi n_layers, n_heads e n_embd)."""
    point: GridPoint
    analyses: list[ModelAnalysis]


def attention_weight_on_role(att: torch.Tensor, src_roles: torch.Tensor, query_mask: torch.Tensor, src_role: Role) -> float:
    """Peso medio dell'attenzione sulle sorgenti con ruolo src_role, sulle sole query selezionate da query_mask.
    Ad esempio 0.7 = in media il 70% dell'attenzione delle query selezionate va su token con ruolo src_role.
    La query stessa conta fra le sorgenti: a G1, quando il target e' il verbo, la query e' il nome del soggetto."""
    if not query_mask.any():
        return float("nan")
    # src_roles e' un tensore di interi: si confronta con .value, non con il membro Role
    src_mask = (src_roles == src_role.value).unsqueeze(1)    # (B, 1, T): broadcast su tutte le query
    weight = (att * src_mask).sum(-1)                        # (B, T): peso di ogni query su src_role
    return weight[query_mask].mean().item()


def build_position_profiles(att: torch.Tensor, src_roles: torch.Tensor, verb_query_mask: torch.Tensor,
                            level: GrammarLevel) -> list[PositionProfile]:
    """Profilo posizionale di una head, un PositionProfile per ogni gruppo (lunghezza del prefisso, numero di avverbi).
    I gruppi possibili si leggono dai parametri del livello: ad esempio G3 -> (0, 0), (0, 1), (0, 2).
    Un gruppo senza query nel test set non produce nessun profilo."""
    params = level.value
    # src_roles e' un tensore di interi: si confronta con .value, non con il membro Role
    # (B, 1): numero di token del prefisso e di avverbi di ogni frase, con broadcast su tutte le query
    prefix_lengths = (src_roles == Role.PREFIX.value).sum(-1, keepdim=True)
    adverb_counts = (src_roles == Role.ADVERB.value).sum(-1, keepdim=True)
    profiles: list[PositionProfile] = []
    for prefix_length in params.prefix_span_values:
        for adverb_count in params.adverb_span_values:
            group_mask = verb_query_mask & (prefix_lengths == prefix_length) & (adverb_counts == adverb_count)
            query_positions = group_mask.nonzero(as_tuple=False)[:, 1]
            # senza query non c'e' nessun peso da mediare
            if query_positions.numel() == 0:
                continue
            query_position = int(query_positions[0].item())
            # la media posizione per posizione ha senso solo se tutte le query del gruppo stanno nella stessa posizione
            if not bool((query_positions == query_position).all()):
                raise RuntimeError(f"le query del gruppo (prefisso {prefix_length}, avverbi {adverb_count}) "
                                   f"non stanno tutte nella posizione {query_position}")
            # (T,): peso medio di ogni posizione sorgente, poi si tengono solo quelle visibili dalla query
            mean_weights = att[group_mask].mean(0)
            profiles.append(PositionProfile(prefix_length=prefix_length, adverb_count=adverb_count,
                                            query_count=query_positions.numel(),
                                            weights=mean_weights[:query_position + 1].tolist()))
    return profiles


@torch.no_grad()
def analyze_model(res: RunState) -> ModelAnalysis:
    """Pesi dell'attenzione e ablazioni (totale e una head alla volta) sul test set."""
    batch = res.encoded.test
    model = res.model

    # i pesi dell'attenzione si leggono per prime, da un forward del modello intatto:
    # ogni Head salva i propri pesi in head.att, e i forward delle ablazioni li sovrascriverebbero
    model.eval()
    model(batch.x)
    src_roles = input_roles(res.splits.test, model.context_window, res.device)
    # query in cui il target e' il verbo: per l'accordo serve il soggetto
    verb_query_mask = batch.role == Role.VERB.value
    # query in cui il target e' l'head-noun del complemento, ad esempio "libro" in "un libro":
    # per la selezione serve il verbo, come nella metrica metrics._verb_object_selection
    head_noun_id_to_verb_class = build_head_noun_id_to_verb_class(res.tok)
    object_query_mask = head_noun_target_mask(batch.y, batch.role, head_noun_id_to_verb_class)
    head_id_to_attention_weights: dict[HeadId, tuple[float, float]] = {}
    head_id_to_position_profiles: dict[HeadId, list[PositionProfile]] = {}
    for head_id in model.head_ids():
        att = model.get_head(head_id).att
        if att is None:
            raise RuntimeError(f"la head {head_id} non ha pesi di attenzione: serve un forward del modello intatto")
        subject_weight = attention_weight_on_role(att, src_roles, verb_query_mask, Role.SUBJECT)
        verb_weight = attention_weight_on_role(att, src_roles, object_query_mask, Role.VERB)
        head_id_to_attention_weights[head_id] = (subject_weight, verb_weight)
        head_id_to_position_profiles[head_id] = build_position_profiles(att, src_roles, verb_query_mask, res.cfg.level)

    fit = evaluate(model, batch, res.tok)
    with ablate(model, model.head_ids()):
        all_ablated = evaluate(model, batch, res.tok)
    heads: dict[HeadId, HeadResult] = {}
    for head_id in model.head_ids():
        with ablate(model, [head_id]):
            ablated = evaluate(model, batch, res.tok)
        subject_weight, verb_weight = head_id_to_attention_weights[head_id]
        heads[head_id] = HeadResult(d_agreement=ablated.subject_verb_agreement - fit.subject_verb_agreement,
                                    d_selection=ablated.verb_object_selection - fit.verb_object_selection,
                                    subject_attention_weight_for_verb=subject_weight,
                                    verb_attention_weight_for_object=verb_weight,
                                    position_profiles=head_id_to_position_profiles[head_id])

    return ModelAnalysis(seed=res.cfg.seed, fit=fit, all_ablated=all_ablated, heads=heads)


def build_head_table(point: GridPoint, analyses: list[ModelAnalysis]) -> Table:
    """Tabella delle head di un livello: una riga per (seed, head), con delta di accordo e selezione con la sola head ablata e pesi dell'attenzione.
    Le righe non si mediano sui seed, perche' l'indice di una head cambia significato da un seed all'altro.
    Il nome della tabella e' il nome del livello seguito da HEAD_SHEET_SUFFIX, ad esempio GrammarLevel.G2 -> "G2_heads", e diventa il nome del foglio Excel."""
    header = ("seed", "L", "H", "d-SV agreement", "d-VO selection",
              "att subject (target verb)", "att verb (target object)")
    rows: list[tuple[str, ...]] = []
    for analysis in analyses:
        for head_id, head_result in analysis.heads.items():
            layer, head = head_id
            rows.append((format_seed(analysis.seed), str(layer), str(head),
                         f"{head_result.d_agreement:+.4f}", f"{head_result.d_selection:+.4f}",
                         f"{head_result.subject_attention_weight_for_verb:.4f}",
                         f"{head_result.verb_attention_weight_for_object:.4f}"))
    return Table(name=f"{point.grammar_level.name}{HEAD_SHEET_SUFFIX}", header=header, rows=rows)


def print_head_table(point: GridPoint, table: Table) -> None:
    """Stampa la tabella delle head di un livello (vedi build_head_table)."""
    print(f"\n=== Head: {point.grammar_level.name}  n_layers={point.n_layers} n_heads={point.n_heads} n_embd={point.n_embd} ===")
    print_table(table.header, table.rows)


def build_total_ablation_table(results: list[LevelAnalysis]) -> Table:
    """Tabella dell'ablazione totale, una riga per configurazione (una per livello).
    Per ogni metrica riporta tre colonne: modello intatto, tutte le head ablate (abl-) e delta dovuto all'ablazione (d-).
    La media ablata e' la media intatta piu' il delta, ma la deviazione standard ablata non si ricava dalle altre due."""
    header = ("liv", "layers", "heads", "embd",
              "loss", "abl-loss", "d-loss",
              "SV agreement", "abl-SV agreement", "d-SV agreement",
              "VO selection", "abl-VO selection", "d-VO selection")
    rows: list[tuple[str, ...]] = []
    for level_analysis in results:
        loss_fit = []
        loss_ablated = []
        loss_delta = []
        agreement_fit = []
        agreement_ablated = []
        agreement_delta = []
        selection_fit = []
        selection_ablated = []
        selection_delta = []
        for analysis in level_analysis.analyses:
            fit = analysis.fit
            ablated = analysis.all_ablated
            loss_fit.append(fit.loss)
            loss_ablated.append(ablated.loss)
            loss_delta.append(ablated.loss - fit.loss)
            agreement_fit.append(fit.subject_verb_agreement)
            agreement_ablated.append(ablated.subject_verb_agreement)
            agreement_delta.append(ablated.subject_verb_agreement - fit.subject_verb_agreement)
            selection_fit.append(fit.verb_object_selection)
            selection_ablated.append(ablated.verb_object_selection)
            selection_delta.append(ablated.verb_object_selection - fit.verb_object_selection)
        point = level_analysis.point
        rows.append((point.grammar_level.name, str(point.n_layers), str(point.n_heads), str(point.n_embd),
                     format_mean_std(loss_fit, signed=False, decimals=4),
                     format_mean_std(loss_ablated, signed=False, decimals=4),
                     format_mean_std(loss_delta, signed=True, decimals=4),
                     format_mean_std(agreement_fit, signed=False, decimals=4),
                     format_mean_std(agreement_ablated, signed=False, decimals=4),
                     format_mean_std(agreement_delta, signed=True, decimals=4),
                     format_mean_std(selection_fit, signed=False, decimals=4),
                     format_mean_std(selection_ablated, signed=False, decimals=4),
                     format_mean_std(selection_delta, signed=True, decimals=4)))
    return Table(name=TOTAL_ABLATION_TABLE_NAME, header=header, rows=rows)


def print_total_ablation(table: Table) -> None:
    """Stampa la tabella dell'ablazione totale (vedi build_total_ablation_table)."""
    print("\n=== Ablazione totale per livello (media +/- std sui seed) ===")
    print_table(table.header, table.rows)


def build_position_rows(point: GridPoint, analysis: ModelAnalysis) -> list[list[str]]:
    """Righe del profilo posizionale di un modello (un seed), una per (head, gruppo), nell'ordine delle colonne di build_position_table.
    Ogni riga ha tante celle di peso quante sono le posizioni visibili dalla query: si allunga a seconda del gruppo."""
    rows: list[list[str]] = []
    for head_id, head_result in analysis.heads.items():
        layer, head = head_id
        for profile in head_result.position_profiles:
            row = [point.grammar_level.name, format_seed(analysis.seed), str(layer), str(head),
                   str(profile.prefix_length), str(profile.adverb_count), str(profile.query_count)]
            for weight in profile.weights:
                row.append(f"{weight:.4f}")
            rows.append(row)
    return rows


def build_position_table(results: list[LevelAnalysis]) -> Table:
    """Tabella unica del profilo posizionale, per tutti i livelli: una riga per (livello, seed, head, gruppo).
    La colonna pos<i> e' la posizione i della sequenza di input, con <bos> in posizione 0 a ogni livello:
    la stessa colonna ha quindi lo stesso significato in tutte le righe, ad esempio pos2 e' la seconda parola della frase.
    Le posizioni che la query non vede restano vuote, quindi l'ultima cella piena di una riga e' la posizione della query."""
    fixed_header = ("liv", "seed", "L", "H", "prefix", "adverbs", "n query")
    rows: list[list[str]] = []
    for level_analysis in results:
        for analysis in level_analysis.analyses:
            rows.extend(build_position_rows(level_analysis.point, analysis))

    # le righe hanno lunghezze diverse: la tabella e' larga quanto la riga piu' lunga
    row_length = len(fixed_header)
    for row in rows:
        row_length = max(row_length, len(row))
    position_header: list[str] = []
    for position in range(row_length - len(fixed_header)):
        position_header.append(f"pos{position}")

    # print_table e write_excel richiedono righe tutte della stessa lunghezza: le righe corte si completano con celle vuote
    padded_rows: list[tuple[str, ...]] = []
    for row in rows:
        padded_rows.append(tuple(row + [""] * (row_length - len(row))))
    return Table(name=POSITION_TABLE_NAME, header=fixed_header + tuple(position_header), rows=padded_rows)


def print_position_table(table: Table) -> None:
    """Stampa la tabella del profilo posizionale (vedi build_position_table)."""
    print("\n=== Peso dell'attenzione per posizione, target verbo (un gruppo per prefisso e avverbi) ===")
    print_table(table.header, table.rows)


def run_head_analysis(base_cfg: TrainConfig, analysis_configs: tuple[GridPoint, ...], seeds: tuple[int, ...]) -> tuple[list[Table], list[LevelAnalysis]]:
    """Per ogni configurazione di analysis_configs (una per livello) carica ogni checkpoint una sola volta e lo analizza.
    Livello, n_layers, n_heads e n_embd vengono dalla configurazione, il resto e il modo di split da base_cfg, il seed da seeds.
    Restituisce due valori:
    - le tabelle stampate: una delle head per livello, nell'ordine di analysis_configs,
      poi quella dell'ablazione totale e quella del profilo posizionale;
    - le analisi di ogni livello, con i valori dei singoli seed, che servono al grafico."""
    t0 = time.perf_counter()
    total_results: list[LevelAnalysis] = []
    tables: list[Table] = []
    for point in analysis_configs:
        analyses: list[ModelAnalysis] = []
        for seed in seeds:
            res = load_grid_checkpoint(replace(build_point_cfg(base_cfg, point), seed=seed))
            analyses.append(analyze_model(res))
        head_table = build_head_table(point, analyses)
        print_head_table(point, head_table)
        tables.append(head_table)
        total_results.append(LevelAnalysis(point=point, analyses=analyses))
    total_table = build_total_ablation_table(total_results)
    print_total_ablation(total_table)
    tables.append(total_table)
    position_table = build_position_table(total_results)
    print_position_table(position_table)
    tables.append(position_table)
    print(f"\ntempo totale: {format_duration(time.perf_counter() - t0)}")
    return tables, total_results


def export_head_analysis_tables(split_mode: SplitMode, tables: list[Table]) -> None:
    """Esporta le tabelle in un solo file Excel, con un foglio per tabella (head di ogni livello, ablazione totale e profilo posizionale).
    Il suffisso del nome e' il nome del SplitMode, ad esempio SplitMode.COMPOSITIONAL -> head_analysis_COMPOSITIONAL.xlsx."""
    write_excel(build_export_path(f"{HEAD_ANALYSIS_FILE_PREFIX}_{split_mode.name}{EXCEL_SUFFIX}"), tables)


def compute_verb_blind_selection_limit() -> float:
    """Selezione massima di un modello che non vede il verbo e conosce solo l'articolo del complemento.
    Per ogni articolo la scelta migliore e' la classe verbale con piu' complementi che iniziano con quell'articolo.
    Ad esempio per "la" e' "amare", con 3 complementi: "la musica", "la neve", "la pioggia".
    Con il lessico attuale il risultato e' 14/42."""
    # articolo -> numero di complementi della classe che ne ha di piu', ad esempio "la" -> 3
    article_to_best_count: dict[str, int] = {}
    complement_count = 0
    for complements in OBJECTS.values():
        articles: list[str] = []
        for complement in complements:
            articles.append(complement.split()[0])
        complement_count += len(complements)
        for article in articles:
            article_to_best_count[article] = max(article_to_best_count.get(article, 0), articles.count(article))
    return sum(article_to_best_count.values()) / complement_count


def build_comparison_panels(results: list[LevelAnalysis]) -> list[ComparisonPanel]:
    """I due pannelli del grafico dell'ablazione totale, accordo e selezione, con i valori di ogni seed."""
    agreement = ComparisonPanel(title="accordo", level_names=[], intact=[], ablated=[], reference=AGREEMENT_CHANCE_LEVEL)
    selection = ComparisonPanel(title="selezione", level_names=[], intact=[], ablated=[],
                                reference=compute_verb_blind_selection_limit())
    for level_analysis in results:
        level_name = level_analysis.point.grammar_level.name
        analyses = level_analysis.analyses
        agreement.level_names.append(level_name)
        agreement.intact.append([analysis.fit.subject_verb_agreement for analysis in analyses])
        agreement.ablated.append([analysis.all_ablated.subject_verb_agreement for analysis in analyses])
        selection.level_names.append(level_name)
        selection.intact.append([analysis.fit.verb_object_selection for analysis in analyses])
        selection.ablated.append([analysis.all_ablated.verb_object_selection for analysis in analyses])
    return [agreement, selection]


def export_comparison_plot(split_mode: SplitMode, results: list[LevelAnalysis]) -> None:
    """Salva il grafico dell'ablazione totale accanto al file Excel.
    Il nome contiene il nome del SplitMode, ad esempio SplitMode.COMPOSITIONAL -> head_analysis_COMPOSITIONAL_comparison.png."""
    out_path = build_export_path(f"{HEAD_ANALYSIS_FILE_PREFIX}_{split_mode.name}{COMPARISON_PLOT_SUFFIX}")
    plot_ablation_comparison(build_comparison_panels(results), f"valore sul test set {split_mode.label()}", out_path)


if __name__ == "__main__":
    # la scelta delle configurazioni si fa sulla tabella composizionale di run_1, quindi si caricano i checkpoint composizionali
    analysis_base_cfg = replace(TrainConfig(), split_mode=SplitMode.COMPOSITIONAL)
    # si analizzano tutti i seed della griglia: l'ablazione totale riporta media +/- std sui seed
    analysis_tables, level_analyses = run_head_analysis(analysis_base_cfg, CHOSEN_CONFIGS, GRID_SEEDS)
    export_head_analysis_tables(analysis_base_cfg.split_mode, analysis_tables)
    export_comparison_plot(analysis_base_cfg.split_mode, level_analyses)
