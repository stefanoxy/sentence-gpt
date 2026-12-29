"""
Suddivisione del corpus in train/val/test/golden. Quali frasi esistono e' definito in grammar.py.

Test e golden sono compositional held-out: si tolgono intere combinazioni (soggetto, verbo),
con tutti i loro avverbi e complementi, quindi la coppia non compare mai nel training.
Le chiavi di test sono scelte in modo che il training contenga sempre ogni soggetto e ogni forma verbale.
Con SplitMode.RANDOM il test e' invece fatto di frasi a caso, per confrontare il training con l'held-out composizionale.
Il golden set resta composizionale in entrambi i casi.
Il validation set e' fatto di frasi a caso del training e serve solo all'early stopping.
Il golden set (GOLDEN_KEYS) e' fisso e non dipende da seed e frazioni.
"""
import enum
import random
from collections import Counter
from dataclasses import dataclass

from grammar import (GOLDEN_KEYS, VERB_FORM_TO_VERB_CLASS, AnnotatedSentence, Role, SubjectVerbKey,
                     get_words_with_role)

# tipo di un elemento lessicale di una chiave
class LexicalKind(enum.Enum):
    SUBJECT = 0
    VERB_FORM = 1


# elemento lessicale di una chiave: (LexicalKind.SUBJECT, "il gatto") oppure (LexicalKind.VERB_FORM, "legge")
LexicalElement = tuple[LexicalKind, str]


class SplitMode(enum.Enum):
    """Modo in cui si ricava il test set.
    Il nome del membro e' il suffisso dei nomi dei file di checkpoint e dei file esportati, ad esempio "COMPOSITIONAL"."""
    COMPOSITIONAL = enum.auto()
    RANDOM = enum.auto()

    def label(self) -> str:
        """Nome del modo nei testi stampati, ad esempio SplitMode.RANDOM -> "random"."""
        if self == SplitMode.COMPOSITIONAL:
            return "composizionale"
        return "random"

    def description(self) -> str:
        """Frase che dice se le combinazioni (soggetto, verbo) del test compaiono nel training."""
        if self == SplitMode.COMPOSITIONAL:
            return "le combinazioni (soggetto, verbo) del test non compaiono nel training"
        return "le combinazioni (soggetto, verbo) del test compaiono anche nel training"


@dataclass
class Splits:
    """Le frasi dei quattro insiemi, restituite da split_corpus. Ad esempio res.splits.test sono le frasi del test set."""
    train: list[AnnotatedSentence]
    val: list[AnnotatedSentence]
    test: list[AnnotatedSentence]
    golden: list[AnnotatedSentence]

    def all_sentences(self) -> list[AnnotatedSentence]:
        """Il corpus intero, ricavato dai quattro insiemi.
        Serve a calcolare context_window e a riconoscere le frasi generate che appartengono al corpus."""
        return self.train + self.val + self.test + self.golden


def get_subject_verb_key(words: list[str], roles: list[Role]) -> SubjectVerbKey:
    """Chiave (soggetto, lemma del verbo) di una frase, ignorando avverbi, complemento e numero del verbo.
    Ad esempio ["il", "gatto", "spesso", "legge", "un", "libro"] -> ("il gatto", "leggere")."""
    # tutti i SUBJECTS sono composti da articolo+nome, per definizione nella grammatica
    subject_words = get_words_with_role(words, roles, Role.SUBJECT)
    # ogni frase ha un solo verbo: se ne estrae l'infinito, partendo dal verbo coniugato
    verb_form = get_words_with_role(words, roles, Role.VERB)[0]
    return (" ".join(subject_words), VERB_FORM_TO_VERB_CLASS[verb_form])


def build_key_to_sentences(sentences: list[AnnotatedSentence]) -> dict[SubjectVerbKey, list[AnnotatedSentence]]:
    """Mappa da chiave (soggetto, verbo) alla lista delle frasi che hanno quella chiave.
    Ad esempio ("il gatto", "leggere") -> tutte le frasi con soggetto "il gatto" e verbo "leggere", per ogni avverbio e complemento."""
    key_to_sentences: dict[SubjectVerbKey, list[AnnotatedSentence]] = {}
    for sentence in sentences:
        words, roles = sentence
        # estrazione dalla frase della coppia (soggetto, verbo) che verra' usata come chiave
        key = get_subject_verb_key(words, roles)
        if key not in key_to_sentences:
            key_to_sentences[key] = []
        key_to_sentences[key].append(sentence)
    return key_to_sentences


def build_key_to_lexical_elements(key_to_sentences: dict[SubjectVerbKey, list[AnnotatedSentence]]) -> dict[SubjectVerbKey, set[LexicalElement]]:
    """Mappa da chiave (soggetto, verbo) all'insieme dei suoi elementi lessicali: il soggetto e ogni forma verbale flessa
    che compare nelle sue frasi.
    Ad esempio con l'accordo soggetto-verbo attivo:
    ("il gatto", "leggere") -> {(LexicalKind.SUBJECT, "il gatto"), (LexicalKind.VERB_FORM, "legge")}.
    Senza accordo le forme sono due:
    {(LexicalKind.SUBJECT, "il gatto"), (LexicalKind.VERB_FORM, "legge"), (LexicalKind.VERB_FORM, "leggono")}."""
    key_to_lexical_elements: dict[SubjectVerbKey, set[LexicalElement]] = {}
    for key, key_sentences in key_to_sentences.items():
        subject, _ = key
        lexical_elements: set[LexicalElement] = {(LexicalKind.SUBJECT, subject)}
        for words, roles in key_sentences:
            verb_form = get_words_with_role(words, roles, Role.VERB)[0]
            lexical_elements.add((LexicalKind.VERB_FORM, verb_form))
        key_to_lexical_elements[key] = lexical_elements
    return key_to_lexical_elements


def is_removable_from_training(lexical_elements: set[LexicalElement],
                               lexical_element_counts: Counter[LexicalElement]) -> bool:
    """True se togliere dal training una chiave con questi elementi lessicali non fa sparire nessun soggetto
    e nessuna forma verbale. lexical_element_counts conta in quante chiavi del training compare ogni elemento."""
    for element in lexical_elements:
        if lexical_element_counts[element] <= 1:
            return False
    return True


def choose_test_keys(shuffled_keys: list[SubjectVerbKey], key_to_lexical_elements: dict[SubjectVerbKey, set[LexicalElement]],
                     test_size: int) -> set[SubjectVerbKey]:
    """Sceglie test_size chiavi di test scorrendo shuffled_keys nell'ordine dato.
    Una chiave va nel test solo se le altre chiavi del training contengono ancora il suo soggetto e tutte le sue forme verbali.
    Solleva ValueError se non si trovano test_size chiavi che rispettino il vincolo."""

    # in quante chiavi del shuffled_keys (ovvero tutte, tranne le golden) compare ogni elemento lessicale. 
    # ad esempio (LexicalKind.SUBJECT, "il gatto") -> 3 se "il gatto" compare in tre chiavi
    lexical_element_counts: Counter[LexicalElement] = Counter()
    for key in shuffled_keys:
        lexical_element_counts.update(key_to_lexical_elements[key])

    # la chiave candidata puo' passare dal train set al test set solo se il train set non perde nessun soggetto e
    # nessuna forma verbale.
    # un elemento lessicale si perde solo se la chiave candidata e' l'unica del training che lo contiene.
    # quindi ogni elemento lessicale della chiave candidata deve comparire in almeno un'altra chiave del training.
    # soggetto e forme possono comparire in chiavi diverse: devono essere visti, ma non insieme.

    # Ad esempio, nel train set la chiave ("il gatto", "mangiare") puo' coprire "il gatto" e
    # la chiave ("la donna", "leggere") puo' coprire "legge", e quindi la chiave candidata ("il gatto", "leggere")
    # puo' essere estratta dal train set e finire nel test set.
    # In questo modo la combinazione "il gatto" + "leggere" compare solo nel test set e mai nel train set.

    # Il test set deve misurare combinazioni mai viste di parole che il train set conosce gia'.
    test_keys : set[SubjectVerbKey] = set()
    for key in shuffled_keys:
        if len(test_keys) == test_size:
            break
        lexical_elements : set[LexicalElement] = key_to_lexical_elements[key]
        if is_removable_from_training(lexical_elements, lexical_element_counts):
            test_keys.add(key)
            lexical_element_counts.subtract(lexical_elements)

    if len(test_keys) < test_size:
        # si solleva un errore invece di ridurre il test set, cosi' il problema resta visibile
        raise ValueError(f"impossibile scegliere {test_size} chiavi di test senza svuotare il training: "
                         f"disponibili {len(test_keys)}. Ridurre test_frac.")
    return test_keys


def split_test_by_keys(key_to_sentences: dict[SubjectVerbKey, list[AnnotatedSentence]], remaining_keys: list[SubjectVerbKey],
                       test_frac: float) -> tuple[list[AnnotatedSentence], list[AnnotatedSentence]]:
    """Held-out composizionale: restituisce (test, train_pool), dove il test contiene intere combinazioni (soggetto, verbo).
    remaining_keys sono le chiavi non golden, gia' mescolate: l'ordine decide quali chiavi vanno nel test (vedi choose_test_keys).
    Le chiavi di test sono la frazione test_frac di remaining_keys.
    Tutte le frasi di una chiave finiscono nello stesso insieme, quindi una chiave tolta dal training non vi compare mai,
    nemmeno in una frase con avverbi diversi.
    Il training conserva sempre ogni soggetto e ogni forma verbale di remaining_keys."""
    test_size = int(len(remaining_keys) * test_frac)
    key_to_lexical_elements = build_key_to_lexical_elements(key_to_sentences)
    test_keys = choose_test_keys(remaining_keys, key_to_lexical_elements, test_size)

    test: list[AnnotatedSentence] = []
    train_pool: list[AnnotatedSentence] = []
    # le chiavi si scorrono in ordine alfabetico e non nell'ordine mescolato, cosi' il pool e' sempre lo stesso
    for key in sorted(remaining_keys):
        if key in test_keys:
            test.extend(key_to_sentences[key])
        else:
            train_pool.extend(key_to_sentences[key])
    return test, train_pool


def split_test_randomly(key_to_sentences: dict[SubjectVerbKey, list[AnnotatedSentence]], remaining_keys: list[SubjectVerbKey],
                        test_frac: float, rnd_generator: random.Random) -> tuple[list[AnnotatedSentence], list[AnnotatedSentence]]:
    """Split random: restituisce (test, train_pool), dove il test e' fatto di frasi a caso e non di chiavi intere.
    Una combinazione (soggetto, verbo) puo' quindi comparire sia nel test sia nel training, con frasi diverse.
    Ad esempio "il gatto legge un libro" nel test e "il gatto spesso legge un libro" nel training.
    Il test contiene la frazione test_frac delle frasi di remaining_keys.
    Non serve alcun vincolo di copertura: il training contiene gia' quasi certamente ogni soggetto e ogni forma verbale."""
    sentences: list[AnnotatedSentence] = []
    for key in sorted(remaining_keys):
        sentences.extend(key_to_sentences[key])
    rnd_generator.shuffle(sentences)
    test_size = int(len(sentences) * test_frac)
    return sentences[:test_size], sentences[test_size:]


def split_corpus(sentences: list[AnnotatedSentence], val_frac: float, test_frac: float, split_mode: SplitMode,
                 rnd_generator: random.Random) -> Splits:
    """Divide il corpus in train, val, test, golden.

    Golden:
      sono le chiavi fisse di GOLDEN_KEYS, due per classe verbale: una con soggetto singolare e una plurale.
      Vengono tolte dal pool per prime, prima dello shuffle.
      Non dipendono quindi da seed, test_frac o val_frac, e il benchmark resta uguale fra esperimenti.
      Ogni chiave esiste in tutti i livelli di GrammarLevel.
      Il golden set e' composizionale anche con SplitMode.RANDOM.

    Test:
      le chiavi rimaste, cioe' tutte tranne le golden, vengono mescolate.
      Con SplitMode.COMPOSITIONAL il test e' un held-out composizionale (vedi split_test_by_keys):
      ogni soggetto e ogni forma verbale compaiono comunque sempre almeno una volta nel training.
      E si garantisce che il test misuri la capacita' del modello su combinazioni mai viste e
      non parole mai viste che, da progettazione, non e' in grado di gestire.
      Con SplitMode.RANDOM il test e' fatto di frasi a caso (vedi split_test_randomly).
      Serve come confronto per vedere cosa cambia nel training rispetto all'held-out composizionale.

    Validation:
      si ricava dal pool di training, cioe' dalle frasi che non sono ne' test ne' golden.
      Si mescolano le frasi (non le chiavi) e se ne prende la frazione val_frac.
      Le chiavi del val compaiono quindi anche nel training, con altre frasi.
      Il val serve solo all'early stopping, non misura la generalizzazione composizionale.

    ValueError se val_frac o test_frac sono fuori intervallo, o se test_frac e' troppo alta per rispettare il vincolo composizionale."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError(f"val_frac deve essere in (0, 1): {val_frac}")
    if not 0.0 < test_frac < 1.0:
        raise ValueError(f"test_frac deve essere in (0, 1): {test_frac}")

    # dizionario nella forma chiave (soggetto, verbo) -> lista delle frasi che hanno soggetto e verbo
    key_to_sentences = build_key_to_sentences(sentences)
    # ogni chiave golden deve esistere nel corpus del livello, altrimenti il golden set resterebbe piu' piccolo del previsto
    # ad esempio ("il micio", "leggere") fallisce perche' "il micio" non e' in SUBJECTS
    for golden_key in GOLDEN_KEYS:
        if golden_key not in key_to_sentences:
            raise KeyError(f"chiave golden assente dal corpus: {golden_key}")

    # le chiavi golden passano per prime al golden set, le altre restano utilizzabili per test e training
    golden: list[AnnotatedSentence] = []
    remaining_keys: list[SubjectVerbKey] = []
    for key in sorted(key_to_sentences):
        if key in GOLDEN_KEYS:
            golden.extend(key_to_sentences[key])
        else:
            remaining_keys.append(key)
    rnd_generator.shuffle(remaining_keys)

    # il test si ritaglia dalle chiavi rimaste, per chiavi intere oppure per frasi a caso
    if split_mode == SplitMode.COMPOSITIONAL:
        test, train_pool = split_test_by_keys(key_to_sentences, remaining_keys, test_frac)
    else:
        test, train_pool = split_test_randomly(key_to_sentences, remaining_keys, test_frac, rnd_generator)

    # poi il validation set si ritaglia dalle frasi rimaste, scelte a caso
    rnd_generator.shuffle(train_pool)
    val_size = int(len(train_pool) * val_frac)
    val = train_pool[:val_size]
    train = train_pool[val_size:]
    return Splits(train=train, val=val, test=test, golden=golden)
