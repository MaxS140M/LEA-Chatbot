# retrieval.py - shared TF-IDF + cosine similarity retrieval (scikit-learn)

import csv
import pickle
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

import preprocessing

#TfidfVectorizer
class TfidfIndex:
    """TF-IDF vectors for a list of documents + nearest-neighbour lookup."""
    def __init__(self, analyzer, penalise_unknown=False):
        self.analyzer = analyzer
        self.penalise_unknown = penalise_unknown
        self.vectorizer = TfidfVectorizer(analyzer=analyzer, sublinear_tf=True)
        self.matrix = None

    def fit(self, documents):
        self.matrix = self.vectorizer.fit_transform(documents)
        return self

    def similarities(self, text):
        """Cosine similarity with every document, or None if no words are shared."""
        query = self.vectorizer.transform([text])
        if query.nnz == 0:
            return None
        return linear_kernel(query, self.matrix).ravel()

    def best(self, text):
        """(index, score) of the most similar document, or (None, 0.0) if none share a word."""
        sims = self.similarities(text)
        if sims is None:
            return None, 0.0
        i = int(sims.argmax())
        score = float(sims[i])
        if self.penalise_unknown:
            score *= self.known_fraction(text)
        return i, score

    def known_fraction(self, text):
        """Share of the input's tokens that appear in the training vocabulary."""
        tokens = self.analyzer(text)
        if not tokens:
            return 0.0
        return sum(t in self.vectorizer.vocabulary_ for t in tokens) / len(tokens)

# Python docs, csv.DictReader: https://docs.python.org/3/library/csv.html#csv.DictReader
def read_csv(path):
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [
            {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
            for row in csv.DictReader(f)
        ]

def _up_to_date(model_path, data_paths):
    if not model_path.exists():
        return False
    saved_at = model_path.stat().st_mtime
    return all(saved_at >= Path(p).stat().st_mtime for p in data_paths if Path(p).exists())

# Load a pickled model, or rebuild it if it's missing, out of date
def load_or_build(model_path, data_paths, build_fn, force=False):
    model_path = Path(model_path)
    if not force and _up_to_date(model_path, data_paths):
        with open(model_path, "rb") as f:
            saved = pickle.load(f)
        if saved.get("config") == preprocessing.CONFIG:
            return saved["model"]

    model = build_fn()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with open(model_path, "wb") as f:
        pickle.dump({"config": preprocessing.CONFIG, "model": model}, f)
    return model
