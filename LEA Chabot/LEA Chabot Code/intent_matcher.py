# intent_matcher.py - top-level intent matching
from pathlib import Path
import preprocessing
import qa_retrieval
import retrieval
import small_talk

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "intents.csv"
MODEL_PATH = BASE_DIR / "models" / "intent_matcher.pkl"

# Intent labels (used by dialogue_manager, transaction and identity)
GREETING = "greeting"
GOODBYE = "goodbye"
HELP = "help"
NAME_STATEMENT = "name_statement"
NAME_QUERY = "name_query"
BOOK = "book"
VIEW_BOOKING = "view_booking"
CHANGE_BOOKING = "change_booking"
CANCEL_BOOKING = "cancel_booking"
SMALL_TALK = "small_talk"
QUESTION = "question"
UNKNOWN = "unknown"

# Scale scores by the share of input words seen in training (retrieval.py).
PENALISE_UNKNOWN_WORDS = True

# Set from evaluation/evaluate.py, Test 4 (best on dev_intents.csv: 0.5).
THRESHOLD = 0.5

# Score needed to interrupt a pending question (Test 4: lowest with no lost answers).
INTERRUPT_THRESHOLD = 0.9

_model = None


# Training examples: data/intents.csv plus the small-talk prompts and QA questions.
def load_examples():
    intents, utterances = [], []
    for row in retrieval.read_csv(DATA_PATH):
        if row.get("intent") and row.get("utterance"):
            intents.append(row["intent"])
            utterances.append(row["utterance"])
    for prompt in small_talk.load_prompts():
        intents.append(SMALL_TALK)
        utterances.append(prompt)
    for question in qa_retrieval.load_pairs()[0]:
        intents.append(QUESTION)
        utterances.append(question)
    return intents, utterances


# Nearest-neighbour matcher using TF-IDF and cosine similarity.
def _build():
    """Stop words are kept, as many intents are mostly stop words ("who am I")."""
    intents, utterances = load_examples()
    index = retrieval.TfidfIndex(preprocessing.preprocess,
                                 penalise_unknown=PENALISE_UNKNOWN_WORDS).fit(utterances)
    return {"index": index, "intents": intents, "utterances": utterances}


def load_or_build(force=False):
    global _model
    data_paths = [DATA_PATH, small_talk.DATA_PATH, *qa_retrieval.DATA_PATHS]
    _model = retrieval.load_or_build(MODEL_PATH, data_paths, _build, force)
    return _model


def best_match(text):
    """Closest example's (intent, score), ignoring the threshold."""
    if _model is None:
        load_or_build()
    i, score = _model["index"].best(text)
    if i is None:
        return UNKNOWN, 0.0
    return _model["intents"][i], score


# Maps a user input to an intent with a confidence score.
def match(text, threshold=THRESHOLD):
    """Return (intent, score); intent is UNKNOWN if score is below threshold."""
    intent, score = best_match(text)
    if score < threshold:
        return UNKNOWN, score
    return intent, score
