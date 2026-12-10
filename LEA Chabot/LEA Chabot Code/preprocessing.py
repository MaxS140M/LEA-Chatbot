# preprocessing.py - shared text preprocessing
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Stemming by default; only one normaliser is used, as lemmas don't work on stems.
NORMALISER = "stem"  # "stem" | "lemma" | "none"
# Saved models store this; if it changes they are rebuilt automatically.
CONFIG = {"normaliser": NORMALISER, "version": 5}
# (resource path for nltk.data.find, package name for nltk.download)
_NLTK_RESOURCES = [
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/stopwords", "stopwords"),
    ("corpora/wordnet", "wordnet"),
    ("corpora/omw-1.4", "omw-1.4"),
    ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
    ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ("taggers/universal_tagset", "universal_tagset"),
]

def ensure_nltk_data():
    """Quietly download NLTK data only if nltk.data.find [1] can't find it."""
    for path, package in _NLTK_RESOURCES:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(package, quiet=True)

ensure_nltk_data()
NEGATIONS = {"not", "no", "nor"}
ALL_STOP_WORDS = set(stopwords.words("english"))

# Ttokeniser splits "I'm" into "i" + "'m", so contractions are stop words too.
CONTRACTIONS = {"'m", "'s", "'re", "'ll", "'ve", "'d"}
STOP_WORDS = (ALL_STOP_WORDS | CONTRACTIONS) - NEGATIONS
_stemmer = PorterStemmer()
_lemmatizer = WordNetLemmatizer()
_POSMAP = {"ADJ": "a", "ADV": "r", "NOUN": "n", "VERB": "v"}

# Lowercase, tokenise, drop punctuation, n't -> not, numbers -> #num unless keep_numbers
def tokenize(text, keep_numbers=False):
    tokens = word_tokenize(text.lower())
    tokens = ["not" if t == "n't" else t for t in tokens]
    if not keep_numbers:
        tokens = ["#num" if any(c.isdigit() for c in t) else t for t in tokens]
    return [t for t in tokens if any(c.isalnum() for c in t)]

# Stemming or lemmatisation.
def normalise(tokens):
    if NORMALISER == "stem":
        return [t if t == "#num" else _stemmer.stem(t) for t in tokens]
    if NORMALISER == "lemma":
        tagged = nltk.pos_tag(tokens, tagset="universal")
        return [
            _lemmatizer.lemmatize(w, _POSMAP[tag]) if tag in _POSMAP else _lemmatizer.lemmatize(w)
            for w, tag in tagged
        ]
    return tokens

# Shared preprocessing stop words are removed only when asked (QA)
def preprocess(text, remove_stopwords=False, keep_numbers=False):
    tokens = tokenize(text, keep_numbers)
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    return normalise(tokens)
    #Returns a token list, so it can be used as CountVectorizer's analyzer