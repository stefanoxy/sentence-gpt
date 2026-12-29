"""
Blocchi Transformer e modello SentenceGPT (decoder-only, in stile GPT-2, pre-norm).

Due strumenti per l'analisi delle head:
  - ogni Head salva in self.att i pesi di attenzione dell'ultimo forward (vedi run_2_head_analysis.py);
  - ablate(model, heads) azzera l'output delle head indicate (vedi run_2_head_analysis.py).
  
  
Codice derivato da ng-video-lecture e nanoGPT di Andrej Karpathy (licenza MIT), con modifiche.
https://github.com/karpathy/ng-video-lecture
https://github.com/karpathy/nanoGPT
Testo della licenza MIT: THIRD_PARTY_LICENSES.txt
"""
import math
from collections.abc import Generator
from contextlib import contextmanager
from typing import cast

import torch
import torch.nn as nn
import torch.nn.functional as F


# identificativo di una head: (indice del layer, indice della head nel layer)
HeadId = tuple[int, int]


class Head(nn.Module):
    """Una singola head di self-attention causale."""

    def __init__(self, n_embd: int, head_dim: int, dropout: float) -> None:
        super().__init__()
        self.query = nn.Linear(n_embd, head_dim, bias=False)
        self.key = nn.Linear(n_embd, head_dim, bias=False)
        self.value = nn.Linear(n_embd, head_dim, bias=False)
        self.dropout = nn.Dropout(dropout)

        # True = la head restituisce zeri (vedi ablate)
        self.ablated = False
        # pesi di attenzione (B, T, T) dell'ultimo forward, prima del dropout; None se la head e' ablata
        self.att: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        """causal_mask e' la maschera (context_window, context_window) costruita da SentenceGPT."""
        B, T, _ = x.shape
        if self.ablated:
            self.att = None
            return torch.zeros(B, T, self.value.out_features, device=x.device, dtype=x.dtype)

        q = self.query(x)  # (B, T, head_dim)
        k = self.key(x)    # (B, T, head_dim)
        v = self.value(x)  # (B, T, head_dim)

        # attenzione scalata: (Q K^T) / sqrt(d_k)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(k.size(-1))  # (B, T, T)
        att = att.masked_fill(causal_mask[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        self.att = att.detach()
        att = self.dropout(att)

        return att @ v  # (B, T, head_dim)


class MultiHeadSelfAttention(nn.Module):
    """Self-attention causale a piu' head: gli output delle Head vengono concatenati e riproiettati."""

    def __init__(self, n_embd: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        if n_embd % n_heads != 0:
            raise ValueError(f"n_embd ({n_embd}) deve essere divisibile per n_heads ({n_heads})")
        head_dim = n_embd // n_heads

        self.heads = nn.ModuleList([
            Head(n_embd, head_dim, dropout)
            for _ in range(n_heads)
        ])
        self.out_proj = nn.Linear(n_embd, n_embd)
        self.resid_dropout = nn.Dropout(dropout)

    def count_heads(self) -> int:
        return len(self.heads)

    def get_head(self, head: int) -> Head:
        # nn.ModuleList restituisce un generico Module: self.heads contiene solo Head, costruite in __init__
        return cast(Head, self.heads[head])

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        out = torch.cat([head(x, causal_mask) for head in self.heads], dim=-1)  # (B, T, n_embd)
        out = self.resid_dropout(self.out_proj(out))
        return out


class FeedForward(nn.Module):
    """MLP posizionale: espande e poi riduce la dimensione, con GELU in mezzo."""

    def __init__(self, n_embd: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TransformerBlock(nn.Module):
    """Un blocco decoder pre-norm: LayerNorm, attention e residual, poi LayerNorm, FeedForward e residual."""

    def __init__(self, n_embd: int, n_heads: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.attn = MultiHeadSelfAttention(n_embd, n_heads, dropout)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ff = FeedForward(n_embd, dropout)

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        # pre-norm + residual (come nel GPT-2): normalizza PRIMA del sotto-layer
        x = x + self.attn(self.ln1(x), causal_mask)
        x = x + self.ff(self.ln2(x))
        return x


class SentenceGPT(nn.Module):
    """Modello decoder-only completo: trasforma una sequenza di id di token in logits sul vocabolario.

    Componenti, nell'ordine in cui vengono applicati:
      1. Embedding del token: ogni id diventa un vettore di dimensione n_embd.
         token_embd e' una tabella di pesi con vocab_size righe e n_embd colonne.
         La riga i contiene il vettore del token con id i.
         L'embedding non calcola nulla: legge la riga corrispondente all'id.
         Ad esempio, se l'id di "gatto" e' 7, il vettore di "gatto" e' la riga 7 della tabella.
         L'input e' una matrice di id con forma (B, T).
         B e' il numero di sequenze elaborate insieme (batch).
         T e' il numero di token di ciascuna sequenza.
         Ad esempio, con B=2 e T=3 l'input e' [[5, 7, 2], [5, 9, 2]].
         La lettura avviene per ogni id e produce un tensore (B, T, n_embd).
         Nell'esempio, la forma passa da (2, 3) a (2, 3, n_embd).
         All'inizio, le righe che rappresentano i singoli token sono numeri casuali (distribuzione normale con std=0.02).
         Durante il training vengono aggiornate come tutti gli altri pesi.
      2. Embedding della posizione: ogni posizione (0, 1, ..., T-1) diventa un vettore di dimensione n_embd.
         position_embd e' una tabella di pesi con context_window righe e n_embd colonne.
         La riga p contiene il vettore della posizione p, indipendentemente dal token che la occupa.
         Le posizioni sono generate con torch.arange(T), quindi valgono 0, 1, ..., T-1.
         Ad esempio, il terzo token di ogni sequenza riceve sempre la riga 2 della tabella.
         Le posizioni formano un tensore (1, T), quindi la lettura produce un tensore (1, T, n_embd).
         La dimensione 1 al posto di B rende il risultato identico per tutte le sequenze del batch.
         Come per i token, le righe partono casuali (normale con std=0.02) e vengono aggiornate nel training.
         Una sequenza non puo' superare context_window token, perche' la tabella non ha altre righe.
      3. Somma dei due embedding, seguita da dropout.
      4. n_layers TransformerBlock in sequenza, ciascuno con attenzione causale e FeedForward.
         Ogni blocco riceve un tensore (B, T, n_embd) e ne restituisce uno con la stessa forma.
         Per questo i blocchi si possono mettere uno dopo l'altro.

         per l'attenzione causale (MultiHeadSelfAttention), ogni token calcola quanto peso dare agli altri token
         per costruire il proprio nuovo vettore.
         Il token in posizione t puo' guardare solo le posizioni 0, 1, ..., t, mai quelle successive.
         Ad esempio, nella sequenza [bos, il, gatto] il token "il" guarda [bos, il] e non "gatto".
         L'attenzione e' divisa in n_heads head, ciascuna con head_dim = n_embd // n_heads.
         Ogni head sceglie a quali token guardare in modo indipendente dalle altre.
         Gli output delle head vengono concatenati e riproiettati su n_embd con out_proj.
         FeedForward:
         Ad ogni posizione viene applicata una rete FeedForward separatamente: Linear(n_embd, 4*n_embd), GELU, Linear(4*n_embd, n_embd).
         La prima Linear espande il vettore, la GELU introduce la non linearita', la seconda Linear lo riporta a n_embd.
      5. LayerNorm finale (ln_f).
      6. Proiezione lineare (head) da n_embd a vocab_size.

    L'embedding della posizione serve perche' l'attenzione da sola non conosce l'ordine dei token.

    Esempio con B=2 sequenze di T=5 token:
        input idx:  (2, 5), ogni valore e' un id di token
        output logits: (2, 5, vocab_size), un punteggio per ogni token del vocabolario in ogni posizione

    I logits alla posizione t servono a predire il token alla posizione t+1.
    Per questo, data una sequenza completa, x = sequenza[:-1] e y = sequenza[1:].
    Ad esempio x = [bos, w1, w2] e y = [w1, w2, eos].
    """
    def __init__(self, vocab_size: int, context_window: int, n_embd: int, n_heads: int, n_layers: int,
                 dropout: float) -> None:
        super().__init__()
        self.context_window = context_window

        self.token_embd = nn.Embedding(vocab_size, n_embd)
        self.position_embd = nn.Embedding(context_window, n_embd)
        self.dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(n_embd, n_heads, dropout)
            for _ in range(n_layers)
        ])
        # maschera causale unica per tutte le head: 1 sotto la diagonale (incluso), 0 sopra.
        # ad esempio con context_window=3: [[1, 0, 0], [1, 1, 0], [1, 1, 1]].
        mask = torch.tril(torch.ones(context_window, context_window))
        self.register_buffer("causal_mask", mask, persistent=False)
        self.ln_f = nn.LayerNorm(n_embd)
        self.head = nn.Linear(n_embd, vocab_size, bias=False)

        # inizializzazione pesi: distribuzione normale su tutti i Linear ed Embedding
        self.apply(self._init_weights_normal_distribution)

    def print_parameter_counts(self, verbose: bool) -> None:
        """Stampa il totale dei parametri e, con verbose, anche quelli propri di ogni modulo."""
        print("\n--- SentenceGPT Model ---")
        if verbose:
            print("Parametri per modulo")
            for name, module in self.named_modules():
                n = sum(p.numel() for p in module.parameters(recurse=False))
                if n > 0:
                    print(f"{name}: {n:,}")
        total_params = sum(p.numel() for p in self.parameters())
        print(f"Totale parametri: {total_params:,}")

    def _init_weights_normal_distribution(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def head_ids(self) -> list[HeadId]:
        """Tutte le head del modello, come (layer, head), in ordine."""
        head_ids: list[HeadId] = []
        for layer in range(len(self.blocks)):
            block = self.get_block(layer)
            for head in range(block.attn.count_heads()):
                head_ids.append((layer, head))
        return head_ids

    def get_block(self, layer: int) -> TransformerBlock:
        # nn.ModuleList restituisce un generico Module: self.blocks contiene solo TransformerBlock, costruiti in __init__
        return cast(TransformerBlock, self.blocks[layer])

    def get_head(self, head_id: HeadId) -> Head:
        layer, head = head_id
        return self.get_block(layer).attn.get_head(head)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        _B, T = idx.shape
        pos = torch.arange(T, device=idx.device).unsqueeze(0)  # (1, T)

        x = self.token_embd(idx) + self.position_embd(pos)  # somma embedding token + posizione
        x = self.dropout(x)

        for block in self.blocks:
            x = block(x, self.causal_mask)

        x = self.ln_f(x)
        return self.head(x)  # (B, T, vocab_size)

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float, top_k: int, eos_id: int) -> torch.Tensor:
        """Generazione autoregressiva: un token alla volta."""
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.context_window:]  # tronchiamo al contesto massimo
            logits = self(idx_cond)
            logits = logits[:, -1, :] / temperature  # solo l'ultimo step

            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = float("-inf")

            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # campiona
            idx = torch.cat([idx, next_id], dim=1)
            if (next_id == eos_id).all():  # fermiamo la generazione se tutte le sequenze hanno raggiunto <eos>
                break
        return idx


@contextmanager
def ablate(model: SentenceGPT, heads: list[HeadId]) -> Generator[None]:
    """Azzera l'output delle head indicate per la durata del blocco with.

    Esempi:
        with ablate(model, [(1, 0)]): ...             # una sola head (Michel et al. 2019)
        with ablate(model, model.head_ids()): ...     # tutta l'attenzione"""
    for head_id in heads:
        model.get_head(head_id).ablated = True
    try:
        yield
    finally:
        for head_id in heads:
            model.get_head(head_id).ablated = False
