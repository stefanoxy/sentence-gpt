"""
Grammatica sintetica PREFIX, SUBJECT, ADVERB, VERB, OBJECT: definisce quali frasi esistono.

"""
import enum
import itertools
from dataclasses import dataclass

@dataclass(frozen=True)
class GrammarLevelParams:
    """Parametri di un livello della grammatica."""
    # False: per ogni soggetto si generano entrambe le forme (singolare/plurale) del verbo, scorrelate dal soggetto
    # True: per ogni soggetto si genera solo la forma del verbo con lo stesso numero del soggetto
    subject_verb_agreement: bool
    # False: il complemento e' pescato da tutto l'inventario, senza vincolo del verbo
    # True: il complemento e' pescato solo fra quelli ammessi dal verbo (vedi OBJECTS)
    # ad esempio "legge" si combina con "un libro" ma non con "una mela"
    verb_object_selection: bool
    # numeri possibili di avverbi interposti fra soggetto e verbo, piu' valori danno distanza variabile
    adverb_span_values: tuple[int, ...]
    # numeri possibili di avverbi del prefisso, con (0,) il soggetto inizia subito dopo <bos>
    prefix_span_values: tuple[int, ...]

"""
Livelli:
  GrammarLevel.G0  nessuna dipendenza
  GrammarLevel.G1  dipendenze adiacenti
  GrammarLevel.G2  distanza soggetto-verbo fissa = 2
  GrammarLevel.G3  distanza soggetto-verbo variabile 1..3
  GrammarLevel.G4  come G3, piu' un prefisso di 0-1 avverbi prima del soggetto
"""
class GrammarLevel(enum.Enum):
    """Livelli della grammatica con relativi parametri.
    Ad esempio GrammarLevel.G2.value.adverb_span_values == (1,).
    """
    # nessuna dipendenza: token indipendenti
    G0 = GrammarLevelParams(subject_verb_agreement=False, verb_object_selection=False,
                            adverb_span_values=(0,), prefix_span_values=(0,))

    # dipendenze ADIACENTI (0 avverbi tra soggetto e verbo)
    G1 = GrammarLevelParams(subject_verb_agreement=True, verb_object_selection=True,
                            adverb_span_values=(0,), prefix_span_values=(0,))

    # dipendenze a distanza FISSA = 2 (1 avverbio interposto)
    G2 = GrammarLevelParams(subject_verb_agreement=True, verb_object_selection=True,
                            adverb_span_values=(1,), prefix_span_values=(0,))

    # dipendenze a distanza VARIABILE 1..3 (0-2 avverbi interposti)
    G3 = GrammarLevelParams(subject_verb_agreement=True, verb_object_selection=True,
                            adverb_span_values=(0, 1, 2), prefix_span_values=(0,))

    # come G3, con un prefisso di 0-1 avverbi prima del soggetto:
    # l'articolo del soggetto sta in posizione 1 oppure 2
    G4 = GrammarLevelParams(subject_verb_agreement=True, verb_object_selection=True,
                            adverb_span_values=(0, 1, 2), prefix_span_values=(0, 1))


# ruoli grammaticali dei token
class Role(enum.Enum):
    SUBJECT = 0
    ADVERB = 1
    VERB = 2
    OBJECT = 3
    EOS = 4
    PADDING = 5
    # avverbio del prefisso, prima del soggetto (solo da GrammarLevel.G4)
    PREFIX = 6


# una frase e' (words, roles): la lista delle parole e il ruolo grammaticale di ciascuna
AnnotatedSentence = tuple[list[str], list[Role]]


def get_words_with_role(words: list[str], roles: list[Role], role: Role) -> list[str]:
    """Parole di una frase che hanno il ruolo dato, nell'ordine in cui compaiono.
    Ad esempio (["il", "gatto", "legge", "un", "libro"], [SUBJECT, SUBJECT, VERB, OBJECT, OBJECT], Role.OBJECT)
    -> ["un", "libro"]."""
    role_words: list[str] = []
    for word, word_role in zip(words, roles):
        if word_role == role:
            role_words.append(word)
    return role_words


# numero grammaticale di soggetti e forme verbali
class GrammaticalNumber(enum.Enum):
    SINGULAR = 0
    PLURAL = 1


# soggetti: (soggetto, numero)
SUBJECTS = [
    ("il gatto", GrammaticalNumber.SINGULAR),   ("i gatti", GrammaticalNumber.PLURAL),
    ("il cane", GrammaticalNumber.SINGULAR),    ("i cani", GrammaticalNumber.PLURAL),
    ("la donna", GrammaticalNumber.SINGULAR),   ("le donne", GrammaticalNumber.PLURAL),
    ("il vecchio", GrammaticalNumber.SINGULAR), ("i vecchi", GrammaticalNumber.PLURAL),
    ("il bambino", GrammaticalNumber.SINGULAR), ("i bambini", GrammaticalNumber.PLURAL),
    ("la bambina", GrammaticalNumber.SINGULAR), ("le bambine", GrammaticalNumber.PLURAL),
    ("il nonno", GrammaticalNumber.SINGULAR),   ("i nonni", GrammaticalNumber.PLURAL),
    ("la nonna", GrammaticalNumber.SINGULAR),   ("le nonne", GrammaticalNumber.PLURAL),
    ("la ragazza", GrammaticalNumber.SINGULAR), ("le ragazze", GrammaticalNumber.PLURAL)
]

# avverbi: invarianti, non hanno genere o forma singolare/plurale
ADVERBS = ["spesso", "sempre", "ancora", "raramente", "semplicemente"]

# avverbi del prefisso, prima del soggetto (solo da GrammarLevel.G4)
# sono avverbi di tempo, distinti da ADVERBS
# sono 3 invece di 5 per contenere la dimensione del corpus
PREFIX_ADVERBS = ["oggi", "ieri", "domani"]

# verbi: classe -> numero -> forma coniugata, in accordo con il numero del soggetto
VERBS = {
    "leggere": {GrammaticalNumber.SINGULAR: "legge", GrammaticalNumber.PLURAL: "leggono"},
    "inseguire": {GrammaticalNumber.SINGULAR: "insegue", GrammaticalNumber.PLURAL: "inseguono"},
    "mangiare": {GrammaticalNumber.SINGULAR: "mangia", GrammaticalNumber.PLURAL: "mangiano"},
    "guardare": {GrammaticalNumber.SINGULAR: "guarda", GrammaticalNumber.PLURAL: "guardano"},
    "osservare": {GrammaticalNumber.SINGULAR: "osserva", GrammaticalNumber.PLURAL: "osservano"},
    "amare": {GrammaticalNumber.SINGULAR: "ama", GrammaticalNumber.PLURAL: "amano"},
    "cercare": {GrammaticalNumber.SINGULAR: "cerca", GrammaticalNumber.PLURAL: "cercano"},
}

# SELEZIONE VERBO/COMPLEMENTO: ogni verbo ammette solo il proprio insieme di complementi
OBJECTS = {
    "leggere":   ["un libro", "il giornale", "una lettera", "la posta", "le carte", "il futuro"],
    "inseguire": ["il postino", "il topo", "la macchina", "il successo", "il ladro", "un sogno"],
    "mangiare":  ["il gelato", "una mela", "la torta", "un panino", "la pasta", "i dolci"],
    "guardare":  ["la luna", "le stelle", "il film", "il mondo", "le foto", "il viale"],
    "osservare":  ["il tramonto", "un insetto", "il prato", "il bosco", "il disegno", "il ricamo"],
    "amare":      ["il vino", "il pane", "le ciliegie", "la musica", "la neve", "la pioggia"],
    "cercare":    ["il maglione", "il portachiavi", "gli amici", "la palla", "il bagno", "le incoerenze"],
}

# chiave (soggetto, verbo) di una frase.
# Per verbo si intende il lemma (la classe verbale), non la forma flessa.
SubjectVerbKey = tuple[str, str]

# golden set: coppie (soggetto, verbo) scelte a mano, due per classe verbale
# per ogni verbo c'e' una coppia con soggetto singolare e una con soggetto plurale
# cosi' l'accordo si verifica su entrambi i numeri per ogni verbo
# i 14 soggetti sono tutti diversi
# ogni chiave esiste in tutti i livelli della grammatica
GOLDEN_KEYS: list[SubjectVerbKey] = [
    ("il gatto", "leggere"),       # singolare
    ("le donne", "leggere"),       # plurale
    ("il bambino", "inseguire"),   # singolare
    ("i cani", "inseguire"),       # plurale
    ("la donna", "mangiare"),      # singolare
    ("le nonne", "mangiare"),      # plurale
    ("il nonno", "guardare"),      # singolare
    ("i vecchi", "guardare"),      # plurale
    ("la bambina", "osservare"),   # singolare
    ("i bambini", "osservare"),    # plurale
    ("il vecchio", "amare"),       # singolare
    ("i nonni", "amare"),          # plurale
    ("la ragazza", "cercare"),     # singolare
    ("le bambine", "cercare"),     # plurale
]


def build_verb_form_to_verb_class() -> dict[str, str]:
    """Mappa da forma verbale flessa alla sua classe verbale, ad esempio "legge" -> "leggere" e "leggono" -> "leggere"."""
    out: dict[str, str] = {}
    for verb_class, number_to_form in VERBS.items():
        for form in number_to_form.values():
            out[form] = verb_class
    return out


# costruita una sola volta all'import, perche' VERBS non cambia mai
VERB_FORM_TO_VERB_CLASS = build_verb_form_to_verb_class()


def build_verb_form_to_opposite_number_form() -> dict[str, str]:
    """Mappa da forma verbale flessa alla forma dello stesso verbo col numero opposto, ad esempio "legge" -> "leggono"."""
    out: dict[str, str] = {}
    for tab in VERBS.values():
        out[tab[GrammaticalNumber.SINGULAR]] = tab[GrammaticalNumber.PLURAL]
        out[tab[GrammaticalNumber.PLURAL]] = tab[GrammaticalNumber.SINGULAR]
    return out


# costruita una sola volta all'import, perche' VERBS non cambia mai
VERB_FORM_TO_OPPOSITE_FORM = build_verb_form_to_opposite_number_form()


def build_object_to_verb_class() -> dict[str, str]:
    """Mappa dall'ultima parola di un complemento alla classe verbale che lo ammette, ad esempio "libro" -> "leggere"."""
    ret: dict[str, str] = {}
    for verb_class, complements in OBJECTS.items():
        for complement in complements:
            # si usa l'ultima parola del complemento, che e' univoca fra le classi
            # l'articolo si ripete fra verbi diversi e quindi si esclude
            ret[complement.split()[-1]] = verb_class
    return ret


# costruita una sola volta all'import, perche' OBJECTS non cambia mai
OBJECT_TO_VERB_CLASS = build_object_to_verb_class()


def _build_sequences_with_repetition(items: list[str], span_values: tuple[int, ...]) -> list[tuple[str, ...]]:
    """Tutte le sequenze ordinate di elementi di items, con ripetizioni, per ogni lunghezza in span_values.
    Ad esempio (["a", "b"], (1, 2)) -> [("a",), ("b",), ("a", "a"), ("a", "b"), ("b", "a"), ("b", "b")]."""
    ret: list[tuple[str, ...]] = []
    for k in span_values:
        # itertools.product con repeat=k genera tutte le sequenze ordinate di k elementi
        for sequence in itertools.product(items, repeat=k):
            ret.append(sequence)
    return ret


def build_all_sentences(level: GrammarLevel) -> list[AnnotatedSentence]:
    """Enumera tutte le frasi generabili dal livello dato: lo spazio e' chiuso e definito dalla grammatica."""
    params = level.value
    prefixes = _build_sequences_with_repetition(PREFIX_ADVERBS, params.prefix_span_values)
    adverb_sequences = _build_sequences_with_repetition(ADVERBS, params.adverb_span_values)

    ret: list[AnnotatedSentence] = []
    for (subj, num) in SUBJECTS:
        subject_words = subj.split()
        for verb_class in VERBS:
            # con l'accordo si prende solo la forma coerente col numero del soggetto
            # senza accordo si generano entrambe le forme, scorrelate dal soggetto
            if params.subject_verb_agreement:
                verb_nums = [num]
            else:
                verb_nums = [GrammaticalNumber.SINGULAR, GrammaticalNumber.PLURAL]

            # con la selezione il complemento e' limitato a quelli ammessi dal verbo
            # senza selezione si usa l'inventario di tutti i verbi, e la dipendenza sparisce
            if params.verb_object_selection:
                complements = OBJECTS[verb_class]
            else:
                complements = []
                for admitted_complements in OBJECTS.values():
                    for admitted_complement in admitted_complements:
                        complements.append(admitted_complement)

            # ogni combinazione di (numero del verbo, complemento, avverbi interposti,
            # prefisso) genera una frase distinta
            for verb_num in verb_nums:
                for complement in complements:
                    complement_words = complement.split()
                    for advs in adverb_sequences:
                        for prefix in prefixes:
                            # parole della frase: prefisso, soggetto, avverbi, verbo coniugato, complemento
                            words = (list(prefix) + subject_words + list(advs)
                                     + [VERBS[verb_class][verb_num]] + complement_words)
                            # ruolo di ciascuna parola, nella stessa posizione di words
                            roles = ([Role.PREFIX] * len(prefix) + [Role.SUBJECT] * len(subject_words)
                                     + [Role.ADVERB] * len(advs) + [Role.VERB]
                                     + [Role.OBJECT] * len(complement_words))
                            ret.append((words, roles))
    return ret
