"""
Entropia di Shannon della grammatica: la loss di chi conosce la distribuzione vera P(x_{t+1} | x_1..x_t).

La grammatica e' enumerabile, quindi la distribuzione si ottiene contando le frasi di grammar.build_all_sentences.
Per ogni posizione si costruiscono i logits della grammatica: log P per le parole possibili, -inf per le altre.
La loss si calcola poi con la stessa funzione che calcola la loss del modello, losses.build_mean_loss.
Sull'intero corpus la loss e' l'entropia sotto la quale nessun modello puo' scendere.
Su un sottoinsieme, ad esempio il training set, e' un riferimento e non un limite.
"""
import math

import torch

from encoding import IGNORE_INDEX, EncodedBatch, Tokenizer, build_full_sequence, encode_corpus
from grammar import AnnotatedSentence, GrammarLevel, build_all_sentences
from losses import build_mean_loss

# prefisso x_1..x_t come tupla di parole, ad esempio ("<bos>", "il", "gatto")
Prefix = tuple[str, ...]

# mappa da prefisso a (mappa da parola successiva alla sua probabilita')
# ad esempio a GrammarLevel.G3 ("<bos>", "il", "gatto") -> {"spesso": 252/1302, ...}
PrefixToNextWordToProbability = dict[Prefix, dict[str, float]]

# la distribuzione dipende solo dal livello e non dal seed: si conta una volta sola per livello
# la chiave e' il livello, ad esempio GrammarLevel.G4
_level_to_distribution: dict[GrammarLevel, PrefixToNextWordToProbability] = {}

# l'entropia dell'intero corpus dipende solo dal livello e non dal seed: si calcola una volta sola per livello
# la chiave e' il livello, ad esempio GrammarLevel.G4
_level_to_corpus_entropy: dict[GrammarLevel, float] = {}


def build_prefix_to_next_word_to_probability(all_sentences: list[AnnotatedSentence]) -> PrefixToNextWordToProbability:
    """Mappa da prefisso a (mappa da parola successiva a P(parola successiva | prefisso)), contata su all_sentences.
    Ad esempio, a GrammarLevel.G3 il prefisso ("<bos>", "il", "gatto") ha la parola "spesso" con probabilita' 252/1302."""
    # la chiave e' il prefisso intero e non una finestra fissa
    # cosi' le probabilita' restano esatte anche con distanza soggetto-verbo variabile
    prefix_to_next_word_to_count: dict[Prefix, dict[str, int]] = {}
    for words, _roles in all_sentences:
        sequence = build_full_sequence(words)
        for t in range(1, len(sequence)):
            prefix = tuple(sequence[:t])
            next_word = sequence[t]
            if prefix not in prefix_to_next_word_to_count:
                prefix_to_next_word_to_count[prefix] = {}
            next_word_to_count = prefix_to_next_word_to_count[prefix]
            next_word_to_count[next_word] = next_word_to_count.get(next_word, 0) + 1

    prefix_to_next_word_to_probability: PrefixToNextWordToProbability = {}
    for prefix, next_word_to_count in prefix_to_next_word_to_count.items():
        prefix_count = sum(next_word_to_count.values())
        next_word_to_probability: dict[str, float] = {}
        for next_word, count in next_word_to_count.items():
            next_word_to_probability[next_word] = count / prefix_count
        prefix_to_next_word_to_probability[prefix] = next_word_to_probability
    return prefix_to_next_word_to_probability


def build_logits_row(next_word_to_probability: dict[str, float], tok: Tokenizer) -> torch.Tensor:
    """Logits (V,) di una posizione: log P per le parole possibili, -inf per tutte le altre.
    Ad esempio {"spesso": 0.5, "sempre": 0.5} -> -inf ovunque, tranne -0.6931 agli id di "spesso" e "sempre".
    Il softmax di questi logits restituisce di nuovo le probabilita' di partenza."""
    row = torch.full((tok.vocab_size(),), float("-inf"))
    for word, probability in next_word_to_probability.items():
        row[tok.token_to_id[word]] = math.log(probability)
    return row


def build_grammar_logits(prefix_to_next_word_to_probability: PrefixToNextWordToProbability, batch: EncodedBatch,
                         tok: Tokenizer) -> torch.Tensor:
    """Logits (B, T, V) della grammatica, con la stessa forma di quelli del modello su batch.
    Le posizioni di padding restano a -inf: la loss le ignora, perche' il loro target e' IGNORE_INDEX.
    Solleva ValueError se il prefisso o la parola target di una posizione mancano dalla grammatica."""
    logits = torch.full((*batch.y.shape, tok.vocab_size()), float("-inf"), device=batch.y.device)
    # la riga di logits di un prefisso dipende solo dal prefisso e non dalla frase che lo contiene.
    # lo stesso prefisso compare in molte frasi, quindi la riga si costruisce una volta sola e poi si copia.
    # ad esempio il prefisso ("<bos>", "il", "gatto") compare in tutte le frasi che iniziano con "il gatto".
    # a GrammarLevel.G4 ogni riga costruita viene riusata in media circa 5 volte.
    # a GrammarLevel.G4 il tempo di questa funzione sul corpus intero scende da circa 18 a circa 5 secondi.
    # lo scopo e' ridurre il tempo, senza cambiare il risultato.
    prefix_to_logits_row: dict[Prefix, torch.Tensor] = {}
    for i, (x_row, y_row) in enumerate(zip(batch.x.tolist(), batch.y.tolist())):
        for t, target_id in enumerate(y_row):
            if target_id == IGNORE_INDEX:
                continue
            # x[t] e' l'ultimo token del prefisso: il prefisso e' x[0..t]
            prefix = tuple(tok.id_to_token[token_id] for token_id in x_row[:t + 1])
            if prefix not in prefix_to_next_word_to_probability:
                raise ValueError(f"prefisso assente dalla grammatica: {prefix}")
            next_word_to_probability = prefix_to_next_word_to_probability[prefix]
            target_word = tok.id_to_token[target_id]
            if target_word not in next_word_to_probability:
                raise ValueError(f"coppia (prefisso, parola successiva) assente dalla grammatica: {(prefix, target_word)}")
            if prefix not in prefix_to_logits_row:
                prefix_to_logits_row[prefix] = build_logits_row(next_word_to_probability, tok)
            logits[i, t] = prefix_to_logits_row[prefix]
    return logits


def entropy_from_probabilities(prefix_to_next_word_to_probability: PrefixToNextWordToProbability,
                               batch: EncodedBatch, tok: Tokenizer) -> float:
    """Entropia in nat sulle frasi di batch, con la distribuzione data.
    Solleva ValueError se una posizione di batch manca dalla distribuzione."""
    logits = build_grammar_logits(prefix_to_next_word_to_probability, batch, tok)
    return build_mean_loss(logits, batch.y).item()


def grammar_entropy(level: GrammarLevel, batch: EncodedBatch, tok: Tokenizer) -> float:
    """Entropia in nat sulle frasi di batch, con la distribuzione contata sul corpus intero del livello.
    La distribuzione si conta solo la prima volta che si vede il livello.
    Solleva ValueError se una posizione di batch manca dal corpus del livello."""
    if level not in _level_to_distribution:
        _level_to_distribution[level] = build_prefix_to_next_word_to_probability(build_all_sentences(level))
    return entropy_from_probabilities(_level_to_distribution[level], batch, tok)


def compute_corpus_entropy(level: GrammarLevel, tok: Tokenizer, context_window: int, device: torch.device) -> float:
    """Entropia della grammatica sull'intero corpus del livello: la loss minima di qualsiasi modello, uguale per tutti i seed.
    Si calcola solo la prima volta che si vede il livello: a G4 costa circa 8 secondi e 300 MB per il tensore dei logits."""
    if level not in _level_to_corpus_entropy:
        corpus_batch = encode_corpus(build_all_sentences(level), tok, context_window, device)
        _level_to_corpus_entropy[level] = grammar_entropy(level, corpus_batch, tok)
    return _level_to_corpus_entropy[level]


def compute_train_entropy(train_sentences: list[AnnotatedSentence], train_batch: EncodedBatch, tok: Tokenizer) -> float:
    """Entropia del training set, con la distribuzione contata sul solo training set.
    train_batch e' il training set gia' codificato, cioe' le stesse frasi di train_sentences.
    E' il pavimento della train loss: il modello impara solo da queste frasi.
    Dipende dal seed, perche' lo split cambia con il seed."""
    distribution = build_prefix_to_next_word_to_probability(train_sentences)
    return entropy_from_probabilities(distribution, train_batch, tok)
