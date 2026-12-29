"""
Cross-entropy sui token target: l'unico punto in cui si scrive la formula della loss.

La usano il training (trainer.py), la valutazione del modello (metrics.py) e l'entropia della grammatica (entropy.py).
I target di padding valgono IGNORE_INDEX (vedi encoding.encode_corpus) e non contano nella loss.
"""
import torch
import torch.nn.functional as F

from encoding import IGNORE_INDEX


def build_mean_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Cross-entropy media sui target che non sono padding: logits (B, T, V), targets (B, T), risultato scalare.
    E' un tensore differenziabile: serve al training.
    Ad esempio con 3 target validi e cross-entropy per token 0.5, 1.0, 1.5 -> 1.0."""
    return F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=IGNORE_INDEX)
