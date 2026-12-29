"""
Generazione di frasi dai prompt con la configurazione scelta con run_1_grid_search.py.
Richiede che run_1_grid_search.py abbia gia' scritto il checkpoint della configurazione scelta.
La configurazione del livello si legge da CHOSEN_CONFIGS in config.py.

Carica il checkpoint di un solo seed e completa ogni prompt in modo autoregressivo.
La generazione e' qualitativa, quindi un seed e' sufficiente.
Non valuta il golden set: il controllo finale e' in run_2_golden_evaluation.py.

    python run_2_inference.py
"""
from dataclasses import replace

import torch

from config import CHOSEN_CONFIGS, GRID_SEEDS, GridPoint, TrainConfig, build_point_cfg
from encoding import build_prompt_sequence
from formatting import format_seed
from grammar import GrammarLevel
from split import SplitMode
from trainer import RunState, load_grid_checkpoint

# prompt scelti per mettere alla prova le due dipendenze grammaticali e alcuni casi limite.
# Il vocabolario dipende dal livello del checkpoint:
# i prompt che contengono parole fuori dal vocabolario vengono saltati.
GENERATION_PROMPTS = [
    "il gatto",                       # soggetto singolare -> atteso verbo singolare + complemento della sua classe
    "i gatti",                        # soggetto plurale -> atteso verbo plurale + complemento della sua classe
    "le ragazze sempre",              # accordo a distanza: un avverbio fra soggetto e verbo
    "il nonno spesso legge",          # verbo gia' dato -> atteso un complemento di leggere
    "i bambini raramente mangiano",   # verbo plurale gia' dato -> atteso un complemento di mangiare
    "ieri i gatti",                   # prefisso + soggetto plurale (solo da GrammarLevel.G4)
    "il criceto",                     # parola sconosciuta: il prompt viene sempre saltato
    "spesso",                         # avverbio interposto come primo token: fuori distribuzione
    "gli",                            # "gli" compare solo nel complemento "gli amici": fuori distribuzione
]


def build_valid_sentences(res: RunState) -> set[str]:
    """Tutte le frasi del corpus del livello, ciascuna come stringa di parole separate da spazi.
    Ad esempio la frase (["il", "gatto", "spesso", "legge", "un", "libro"], ruoli) -> "il gatto spesso legge un libro"."""
    valid_sentences: set[str] = set()
    for words, _roles in res.splits.all_sentences():
        valid_sentences.add(" ".join(words))
    return valid_sentences


def generate_from_prompts(res: RunState, prompts: list[str], temperature: float, top_k: int) -> None:
    """Completa ogni prompt in modo autoregressivo; salta i prompt con parole fuori dal vocabolario.
    Ogni frase generata e' marcata come valida se appartiene al corpus del livello, altrimenti come NON valida."""
    print("\n--- Generazione ---")
    valid_sentences = build_valid_sentences(res)
    for prompt in prompts:
        try:
            prompt_ids = res.tok.encode(build_prompt_sequence(prompt.split()))
        except ValueError as error:
            print(f"{prompt!r:<32} -> saltato, {error}")
            continue
        idx = torch.tensor([prompt_ids], dtype=torch.long, device=res.device)
        out = res.model.generate(idx, max_new_tokens=res.model.context_window, temperature=temperature,
                                 top_k=top_k, eos_id=res.tok.eos_id())
        generated = res.tok.decode(out[0].tolist())
        if generated in valid_sentences:
            validity = "valida"
        else:
            validity = "NON valida"
        print(f"{prompt!r:<32} -> {generated!r} [{validity}]")


def find_chosen_point(level: GrammarLevel, chosen_configs: tuple[GridPoint, ...]) -> GridPoint:
    """Punto di chosen_configs che appartiene al livello level.
    Ad esempio GrammarLevel.G1 -> GridPoint(grammar_level=GrammarLevel.G1, n_embd=16, n_layers=1, n_heads=2)."""
    for point in chosen_configs:
        if point.grammar_level == level:
            return point
    raise KeyError(f"nessuna configurazione scelta per il livello {level.name} in CHOSEN_CONFIGS")


def run_generation(cfg: TrainConfig, prompts: list[str], temperature: float, top_k: int) -> None:
    """Carica il checkpoint indicato da cfg (livello, n_layers, n_heads, n_embd e seed), stampa i suoi parametri e genera dai prompt."""
    print(f"========== seed {format_seed(cfg.seed)} ==========")
    res = load_grid_checkpoint(cfg)
    best_step, _best_train_loss, best_val_loss, _best_test_loss = res.best_entry()
    print(f"pesi dello step {best_step} (val loss {best_val_loss:.4f})")
    res.model.print_parameter_counts(verbose=True)
    # il campionamento usa il seed del checkpoint: rilanciando lo script si ottengono le stesse frasi
    torch.manual_seed(cfg.seed)
    generate_from_prompts(res, prompts, temperature, top_k)


if __name__ == "__main__":
    INFERENCE_LEVEL = GrammarLevel.G4
    # il checkpoint deve essere un punto della griglia: si usa il primo seed di GRID_SEEDS
    INFERENCE_SEED = GRID_SEEDS[0]

    # la configurazione del livello e' quella scelta in CHOSEN_CONFIGS, come in run_2_golden_evaluation
    # la scelta si fa sulla tabella composizionale di run_1, quindi si carica il checkpoint composizionale
    inference_point = find_chosen_point(INFERENCE_LEVEL, CHOSEN_CONFIGS)
    inference_base_cfg = replace(TrainConfig(), split_mode=SplitMode.COMPOSITIONAL, seed=INFERENCE_SEED)
    inference_cfg = build_point_cfg(inference_base_cfg, inference_point)
    run_generation(cfg=inference_cfg, prompts=GENERATION_PROMPTS, temperature=0.8, top_k=5)
