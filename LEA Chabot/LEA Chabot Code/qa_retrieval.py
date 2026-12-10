# qa_retrieval.py - question answering by retrieval

from pathlib import Path

import preprocessing
import retrieval

BASE_DIR = Path(__file__).resolve().parent
# Agency FAQ (written by me) and the module QA dataset, both with Question/Answer columns.
DATA_PATHS = [BASE_DIR / "data" / "faq.csv", BASE_DIR / "data" / "qa.csv"]
MODEL_PATH = BASE_DIR / "models" / "qa_retrieval.pkl"

# Set from evaluation/evaluate.py
THRESHOLD = 0.5
_model = None

# scikit-learn docs, CountVectorizer https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html
def qa_analyzer(doc):
    """QA keeps only content words: stop words removed, real numbers kept [1]."""
    return preprocessing.preprocess(doc, remove_stopwords=True, keep_numbers=True)

def load_pairs():
    questions, answers = [], []
    for path in DATA_PATHS:
        for row in retrieval.read_csv(path):
            if row.get("question") and row.get("answer"):
                questions.append(row["question"])
                answers.append(row["answer"])
    return questions, answers

# TF-IDF, cosine similarity.
def _build():
    questions, answers = load_pairs()
    index = retrieval.TfidfIndex(qa_analyzer).fit(questions)
    return {"index": index, "questions": questions, "answers": answers}

def load_or_build(force=False):
    global _model
    _model = retrieval.load_or_build(MODEL_PATH, DATA_PATHS, _build, force)
    return _model

def best_match(text):
    """(index, score) of the most similar question, ignoring the threshold."""
    if _model is None:
        load_or_build()
    return _model["index"].best(text)

# Answers with the closest stored question's answer and a confidence score.
def answer(text, threshold=THRESHOLD):
    """Return (answer, score); answer is None if nothing is similar enough."""
    i, score = best_match(text)
    if i is None or score < threshold:
        return None, score
    return _model["answers"][i], score
