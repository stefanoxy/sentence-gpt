"""
Encoding delle frasi: tokenizer, token speciali, sequenze di token e tensori per il modello.
Le frasi sono definite nella grammatica, la logica di split con compositional held-out e' in split.py,
la preparazione dei dati e' in trainer.py.

Una frase e' sempre rappresentata come AnnotatedSentence di grammar.py:
(words, roles), cioe' la lista delle parole e il ruolo grammaticale di ciascuna.
"""
from dataclasses import dataclass

import torch

from grammar import AnnotatedSentence, Role
from split import Splits


# Questo valore e' inserito nel vettore y, associato al padding presente nel vettore x in fase di training.
# Lo scopo e' fare ignorare questo valore ed escluderlo dalle metriche.
IGNORE_INDEX = -100


class Tokenizer:
    # token speciali di inizio frase, fine frase e riempimento
    BOS = "<bos>"
    EOS = "<eos>"
    PAD = "<pad>"
    SPECIALS = [BOS, EOS, PAD]

    id_to_token: list[str]
    token_to_id: dict[str, int]

    def __init__(self, unique_words: set[str]) -> None:
        """Associa al vocabolario dalle parole uniche del corpus gli id.
        L'id di un token e' la sua posizione in id_to_token: prima i token speciali, poi le parole in ordine alfabetico.
        Ad esempio {"il", "gatto"} -> id_to_token = ["<bos>", "<eos>", "<pad>", "gatto", "il"],
        token_to_id["il"] = 4."""
        self.id_to_token = self.SPECIALS + sorted(unique_words)
        self.token_to_id = {token: idx for idx, token in enumerate(self.id_to_token)}

    def eos_id(self) -> int:
        """Id del token di fine frase, ad esempio 1: i token speciali sono i primi del vocabolario."""
        return self.token_to_id[self.EOS]

    def pad_id(self) -> int:
        """Id del token di riempimento, ad esempio 2."""
        return self.token_to_id[self.PAD]

    def special_ids(self) -> list[int]:
        """Id dei token speciali, ad esempio [0, 1, 2] per BOS, EOS e PAD."""
        special_ids: list[int] = []
        for token in self.SPECIALS:
            special_ids.append(self.token_to_id[token])
        return special_ids

    def vocab_size(self) -> int:
        """Numero di token del vocabolario, token speciali compresi."""
        return len(self.id_to_token)

    def encode(self, tokens: list[str]) -> list[int]:
        """Trasformazione da token a id, senza aggiungere token speciali.
        I token speciali devono essere passati direttamente a questo metodo, se desiderati.
        Ad esempio ["<bos>", "il", "gatto"] -> [0, 4, 3].
        Solleva ValueError se uno o piu' token non sono nel vocabolario."""
        unknown_tokens: list[str] = []
        for token in tokens:
            if token not in self.token_to_id:
                unknown_tokens.append(token)
        if unknown_tokens:
            raise ValueError(f"token fuori dal vocabolario: {unknown_tokens}")
        ids: list[int] = []
        for token in tokens:
            ids.append(self.token_to_id[token])
        return ids

    def decode(self, ids: list[int]) -> str:
        """Trasformazione da id a token, omettendo i token speciali."""
        words: list[str] = []
        special_ids = self.special_ids()
        for token_id in ids:
            if token_id not in special_ids:
                words.append(self.id_to_token[token_id])
        return " ".join(words)


def build_prompt_sequence(words: list[str]) -> list[str]:
    """Le parole di un prompt per l'inferenza, con <bos> in testa.
    <eos> non viene messo in coda, perche' il modello deve continuare la frase.
    Ad esempio ["il", "gatto"] -> ["<bos>", "il", "gatto"]."""
    return [Tokenizer.BOS] + words


def build_full_sequence(words: list[str]) -> list[str]:
    """Completa la sequenza di parole di una frase completa, con BOS in testa e EOS in coda.
    Ad esempio ["il", "gatto"] -> ["<bos>", "il", "gatto", "<eos>"]."""
    return [Tokenizer.BOS] + words + [Tokenizer.EOS]


def tokenizer_from_sentences(sentences: list[AnnotatedSentence]) -> Tokenizer:
    """Costruisce il Tokenizer partendo dalle parole delle frasi del corpus."""
    unique_words: set[str] = set()
    for words, _roles in sentences:
        unique_words.update(words)
    return Tokenizer(unique_words)


def build_padded_roles(roles: list[Role], context_window: int) -> list[Role]:
    """Ruoli di una sequenza completa, allineati ai token di encode_corpus: <bos> e padding valgono Role.PADDING, 
    <eos> vale Role.EOS.
    Ad esempio [SUBJECT, VERB] con context_window=4 -> [PADDING, SUBJECT, VERB, EOS, PADDING]."""
    padded_roles = [Role.PADDING] + list(roles) + [Role.EOS]
    n_padding = (context_window + 1) - len(padded_roles)
    return padded_roles + [Role.PADDING] * n_padding


def _to_tensor(data: list[list[int]], device: torch.device) -> torch.Tensor:
    return torch.tensor(data, dtype=torch.long, device=device)


def build_role_matrix(sentences: list[AnnotatedSentence], context_window: int, device: torch.device) -> torch.Tensor:
    """Tensore (frasi, context_window + 1) dei ruoli di ogni frase, nella forma di build_padded_roles.
    Da qui si ottengono due viste per slicing: [:, 1:] per i target (usata da encode_corpus), [:, :-1] per gli input.
    Ad esempio [SUBJECT, VERB] con context_window=4 -> riga [PADDING, SUBJECT, VERB, EOS, PADDING] in interi."""
    role_rows: list[list[int]] = []
    for _words, roles in sentences:
        padded_roles = build_padded_roles(roles, context_window)
        # padded_roles contiene membri di Role: il tensore deve contenere interi, quindi si estrae .value
        role_rows.append([r.value for r in padded_roles])
    return _to_tensor(role_rows, device)


@dataclass
class EncodedBatch:
    """Un insieme di frasi codificate, rappresentate in tre tensori (batch di frasi, token):
    x = sequenza[:-1], y = sequenza[1:], role allineato a y.
    Ad esempio x = [bos, w1, w2], y = [w1, w2, eos]."""
    x: torch.Tensor
    y: torch.Tensor
    role: torch.Tensor


def encode_corpus(sentences: list[AnnotatedSentence], tok: Tokenizer, context_window_length: int,
                  device: torch.device) -> EncodedBatch:
    """Codifica le frasi in un EncodedBatch."""
    X: list[list[int]] = []
    Y: list[list[int]] = []
    pad_id = tok.pad_id()

    for words, _roles in sentences:
        ids = tok.encode(build_full_sequence(words))
        # tutte le frasi devono avere la stessa lunghezza, per essere impilate in un unico tensore (batch, token).
        # la lunghezza di X e Y e' context_window_length.
        # Poiche' X e Y si ottengono togliendo un token a ids (in testa o in coda), ids e' lungo context_window_length + 1.
        # Nell'elaborazione, dopo aver tolto un token, X e Y sono lunghi context_window_length, quanto accetta il modello.
        # ad esempio con context_window_length=6: [<bos>, il, gatto, dorme, <eos>] -> [<bos>, il, gatto, dorme, <eos>, <pad>, <pad>].
        ids += [pad_id] * ((context_window_length + 1) - len(ids))
        # salva frase in ingresso
        X.append(ids[:-1])
        target_ids: list[int] = []
        for token_id in ids[1:]:
            if token_id == pad_id:
                target_ids.append(IGNORE_INDEX)
            else:
                target_ids.append(token_id)
        # salva frase attesa, praticamente gli stessi ids, con uno shift di un posto.
        # il modello impara a prevedere il token successivo. 
        # In ogni posizione t, il modello riceve in ingresso il token t e deve indovinare il token t+1. 
        # Servono quindi due sequenze sfalsate di una posizione
        Y.append(target_ids)
    # i ruoli sono lunghi context_window_length + 1: come per Y, si toglie il primo
    role_matrix = build_role_matrix(sentences, context_window_length, device)
    return EncodedBatch(x=_to_tensor(X, device), y=_to_tensor(Y, device), role=role_matrix[:, 1:])


@dataclass
class EncodedSplits:
    """I quattro insiemi di Splits, ciascuno gia' codificato in un EncodedBatch.
    Ad esempio res.encoded.test sono i tensori delle frasi del test set, le stesse di res.splits.test."""
    train: EncodedBatch
    val: EncodedBatch
    test: EncodedBatch
    golden: EncodedBatch


def build_encoded_splits(splits: Splits, tok: Tokenizer, context_window: int, device: torch.device) -> EncodedSplits:
    """Unico punto in cui si codificano i quattro insiemi: ogni insieme si codifica una volta sola e poi si riusa."""
    return EncodedSplits(train=encode_corpus(splits.train, tok, context_window, device),
                         val=encode_corpus(splits.val, tok, context_window, device),
                         test=encode_corpus(splits.test, tok, context_window, device),
                         golden=encode_corpus(splits.golden, tok, context_window, device))


def input_roles(sentences: list[AnnotatedSentence], context_window: int, device: torch.device) -> torch.Tensor:
    """Ruolo del token di input x[t], sfasato di uno rispetto a encode_corpus: x[0] e' <bos> e non ha ruolo."""
    role_matrix = build_role_matrix(sentences, context_window, device)
    return role_matrix[:, :-1]
