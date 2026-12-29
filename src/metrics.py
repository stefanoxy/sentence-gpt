"""
Metriche del modello: loss globale, piu' accordo e selezione.
"""
from dataclasses import dataclass

import torch

from encoding import EncodedBatch, Tokenizer
from grammar import OBJECT_TO_VERB_CLASS, VERB_FORM_TO_OPPOSITE_FORM, Role
from losses import build_mean_loss
from model import SentenceGPT


@dataclass
class Metrics:
    """Tutte le metriche del modello su un insieme di frasi."""
    loss: float
    subject_verb_agreement: float
    verb_object_selection: float


def build_hit_rate(outcomes: list[bool]) -> float:
    """Frazione di esiti True. Ad esempio [True, True, False, True] -> 0.75.
    Solleva ValueError se outcomes e' vuota, perche' la frazione non e' definita."""
    if len(outcomes) == 0:
        raise ValueError("nessun esito su cui calcolare la frazione di successi: outcomes e' vuota")
    n_hits = 0
    for outcome in outcomes:
        if outcome:
            n_hits += 1
    return n_hits / len(outcomes)


@torch.no_grad()
def evaluate(model: SentenceGPT, batch: EncodedBatch, tok: Tokenizer) -> Metrics:
    """Tutte le metriche del modello su un batch di encoding.encode_corpus, con un solo forward."""
    x = batch.x
    y = batch.y
    role = batch.role
    model.eval()
    logits = model(x)
    loss = build_mean_loss(logits, y).item()
    head_noun_id_to_verb_class = build_head_noun_id_to_verb_class(tok)
    return Metrics(loss=loss,
                   subject_verb_agreement=_subject_verb_agreement(logits, y, role, tok),
                   verb_object_selection=_verb_object_selection(logits, y, role, head_noun_id_to_verb_class))


def _subject_verb_agreement(logits: torch.Tensor, y: torch.Tensor, role: torch.Tensor, tok: Tokenizer) -> float:
    """Accordo a coppia minima: il logit della forma vera batte quello dello stesso verbo col numero opposto, ad esempio "legge" contro "leggono"."""
    id_to_opposite_id: dict[int, int] = {}
    for form, opposite in VERB_FORM_TO_OPPOSITE_FORM.items():
        if form in tok.token_to_id and opposite in tok.token_to_id:
            id_to_opposite_id[tok.token_to_id[form]] = tok.token_to_id[opposite]

    # role e' un tensore di interi: si confronta con Role.VERB.value, non con il membro Role
    target_positions = (role == Role.VERB.value).nonzero(as_tuple=False)
    target_logits = logits[target_positions[:, 0], target_positions[:, 1], :]
    true_ids = y[target_positions[:, 0], target_positions[:, 1]].tolist()
    # True se la forma vera batte quella opposta, False altrimenti
    outcomes: list[bool] = []
    for row, true_id in enumerate(true_ids):
        if true_id not in id_to_opposite_id:
            continue
        opposite_id = id_to_opposite_id[true_id]
        outcomes.append(bool(target_logits[row, true_id] > target_logits[row, opposite_id]))
    return build_hit_rate(outcomes)


def build_head_noun_id_to_verb_class(tok: Tokenizer) -> dict[int, str]:
    """Mappa dall'id dell'head-noun di un complemento alla classe verbale che lo ammette, ad esempio l'id di "libro" -> "leggere".
    Contiene solo i nomi presenti nel vocabolario."""
    head_noun_id_to_verb_class: dict[int, str] = {}
    for head_noun, verb_class in OBJECT_TO_VERB_CLASS.items():
        if head_noun in tok.token_to_id:
            head_noun_id_to_verb_class[tok.token_to_id[head_noun]] = verb_class
    return head_noun_id_to_verb_class


def head_noun_target_mask(y: torch.Tensor, role: torch.Tensor,
                          head_noun_id_to_verb_class: dict[int, str]) -> torch.Tensor:
    """Maschera (B, T) delle posizioni in cui il target e' l'head-noun di un complemento, ad esempio "libro" in "un libro"."""
    head_noun_ids = list(head_noun_id_to_verb_class)
    # role e' un tensore di interi: si confronta con Role.OBJECT.value, non con il membro Role
    return (role == Role.OBJECT.value) & torch.isin(y, torch.tensor(head_noun_ids, device=y.device))


def _verb_object_selection(logits: torch.Tensor, y: torch.Tensor, role: torch.Tensor,
                           head_noun_id_to_verb_class: dict[int, str]) -> float:
    """Selezione verbale: fra gli head-noun, l'argmax ha la classe di complemento ammessa dal verbo."""
    head_noun_ids = list(head_noun_id_to_verb_class)

    target_positions = head_noun_target_mask(y, role, head_noun_id_to_verb_class).nonzero(as_tuple=False)
    target_logits = logits[target_positions[:, 0], target_positions[:, 1], :]
    # argmax ristretto ai soli head-noun
    predicted_ids = [head_noun_ids[i] for i in target_logits[:, head_noun_ids].argmax(-1).tolist()]
    true_ids = y[target_positions[:, 0], target_positions[:, 1]].tolist()
    # True se la classe prevista coincide con quella vera, False altrimenti
    outcomes: list[bool] = []
    for predicted_id, true_id in zip(predicted_ids, true_ids):
        outcomes.append(head_noun_id_to_verb_class[predicted_id] == head_noun_id_to_verb_class[true_id])
    return build_hit_rate(outcomes)
