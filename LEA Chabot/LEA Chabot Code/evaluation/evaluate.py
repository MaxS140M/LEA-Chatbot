# evaluation/evaluate.py - evaluates the chatbot (run from the project folder: python evaluation/evaluate.py)

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import dialogue_manager
import intent_matcher 
import preprocessing 
import qa_retrieval
import retrieval
import small_talk

TESTS = HERE / "test_sets"
OUT = HERE / "results"
THRESHOLDS = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 to 0.9
UNKNOWN = intent_matcher.UNKNOWN
SAME_HANDLING = {"name_statement": "name", "name_query": "name"}  # both go to identity.py
LOST_ANSWER_COST = 10  # losing the user's answer vs asking again (test 4)

BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
    "axes.labelcolor": INK, "axes.edgecolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK_2, "axes.spines.top": False, "axes.spines.right": False,
})

# Merge intents that are handled by the same module.
def norm(intent):
    return SAME_HANDLING.get(intent, intent)

# Read a test set CSV into a list of dicts.
def read(name):
    return retrieval.read_csv(TESTS / name)

# Save a figure to evaluation/results/.
def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}")

def heading(text):
    print(f"\n{'=' * 60}\n{text}\n{'=' * 60}")




# Test 1: intent routing (held-out set)

def test_intent_routing(rows):
    heading("Test 1: Intent routing (held-out set)")
    train_y, train_x = intent_matcher.load_examples()   # (intents, sentences)
    y_test = [norm(r["expected"]) for r in rows]
    x_test = [r["text"] for r in rows]
    y_pred = [norm(dialogue_manager.route(t)) for t in x_test]

    # Baseline
    dummy = DummyClassifier(strategy="most_frequent").fit(train_x, [norm(y) for y in train_y])
    y_base = dummy.predict(x_test)

    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print(f"Macro F1: {f1_score(y_test, y_pred, average='macro', zero_division=0):.2f}")
    print(f"Baseline (always '{y_base[0]}') accuracy: {accuracy_score(y_test, y_base):.3f}")
    print(f"Baseline macro F1: {f1_score(y_test, y_base, average='macro', zero_division=0):.2f}")
    print("Classification report:\n", classification_report(y_test, y_pred, zero_division=0))

    # The inputs the bot got wrong
    errors = [(x, t, p) for x, t, p in zip(x_test, y_test, y_pred) if t != p]
    print(f"Errors ({len(errors)}), of which {sum(p == UNKNOWN for _, _, p in errors)} went to unknown:")
    for x, t, p in errors:
        print(f"  '{x}': expected {t}, got {p}")


    # Figure 1: confusion matrix as a heatmap.
    labels = sorted(set(y_test) | set(y_pred))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(7.4, 6.2))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, mask=(cm == 0),
                xticklabels=labels, yticklabels=labels, linewidths=1, linecolor="white", ax=ax)
    ax.set_xlabel("Predicted intent")
    ax.set_ylabel("True intent")
    ax.set_title("Intent routing: confusion matrix (held-out)", loc="left", fontsize=11)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    save(fig, "fig_intent_confusion.png")



# Test 2: cross-validation (training data)


# The chatbot's matcher as a scikit-learn classifier, fitted on training folds only.
class NearestExample(BaseEstimator, ClassifierMixin):
    def __init__(self, normaliser="stem"):
        self.normaliser = normaliser

    def fit(self, X, y):
        preprocessing.NORMALISER = self.normaliser
        self.index_ = retrieval.TfidfIndex(preprocessing.preprocess,
                                           penalise_unknown=intent_matcher.PENALISE_UNKNOWN_WORDS).fit(list(X))
        self.labels_ = list(y)
        self.classes_ = np.unique(y)
        return self

    def predict(self, X):
        preprocessing.NORMALISER = self.normaliser
        out = []
        for text in X:
            i, _ = self.index_.best(text)
            out.append(self.labels_[i] if i is not None else UNKNOWN)
        return np.array(out)


# Same preprocessing and TF-IDF as the chatbot, then a trained classifier
def trained(model):
    return make_pipeline(CountVectorizer(analyzer=preprocessing.preprocess),
                         TfidfTransformer(sublinear_tf=True), model)

def test_cross_validation():
    heading("Test 2: 10-fold cross-validation (training data)")
    rows = retrieval.read_csv(intent_matcher.DATA_PATH)
    X = np.array([r["utterance"] for r in rows])
    y = np.array([norm(r["intent"]) for r in rows])
    classifiers = {
        "Stemming (used)": NearestExample("stem"),
        "Lemmatisation": NearestExample("lemma"),
        "No normalisation": NearestExample("none"),
        # Lab 2: trained classifiers on the same TF-IDF features, same folds.
        "Logistic regression": trained(LogisticRegression(max_iter=1000)),
        "Naive Bayes": trained(MultinomialNB()),
        "Linear SVM": trained(LinearSVC()),
        "Baseline": DummyClassifier(strategy="most_frequent"),
    }
    kfold = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    original = preprocessing.NORMALISER
    scores = {}
    for name, classifier in classifiers.items():
        scores[name] = cross_val_score(classifier, X, y, cv=kfold, scoring="accuracy")
        print(f"{name}:")
        print("  Cross-validation scores:", np.round(scores[name], 2))
        print(f"  Average accuracy: {np.mean(scores[name]):.3f}")
    preprocessing.NORMALISER = original
    print(f"({len(rows)} training sentences)")
    return scores



# Test 3: statistical tests


# Holm correction
def holm(p_values):
    m = len(p_values)
    adjusted = [0.0] * m
    running_max = 0.0
    for k, i in enumerate(sorted(range(m), key=lambda i: p_values[i])):
        running_max = max(running_max, min(1.0, (m - k) * p_values[i]))
        adjusted[i] = running_max
    return adjusted

def test_statistics(scores, alpha=0.05):
    heading("Test 3: Wilcoxon signed-rank tests, Holm-corrected")
    # Each alternative vs the bot's matcher; folds overlap, so p-values are only indicative.
    used = next(iter(scores))
    pairs = [(used, other) for other in scores if other != used]
    raw_p = [wilcoxon(scores[a], scores[b]).pvalue for a, b in pairs]
    for (a, b), p_raw, p_adj in zip(pairs, raw_p, holm(raw_p)):
        print(f"{a} vs {b}: raw p = {p_raw:.4f}, Holm p = {p_adj:.4f}, significant = {p_adj < alpha}")


# # Test 4: thresholds

def apply_threshold(scored, threshold, below):
    return [pred if score >= threshold else below for pred, score in scored]


def test_thresholds(dev):
    heading("Test 4: Thresholds (development sets)")

    # Score each input once, then try every threshold.

    intent_scored = [intent_matcher.best_match(r["text"]) for r in dev["intents"]]
    intent_true = [norm(r["expected"]) for r in dev["intents"]]

    qa_scored = []
    for r in dev["qa"]:
        i, score = qa_retrieval.best_match(r["question"])
        qa_scored.append((qa_retrieval._model["answers"][i] if i is not None else "", score))

    qa_true = [r["expected"] for r in dev["qa"]]
    st_rows = [r for r in dev["intents"] if r["expected"] in ("small_talk", UNKNOWN)]
    st_scored = [((t is not None), s) for t, s in (small_talk.best_match(r["text"]) for r in st_rows)]
    st_true = [r["expected"] == "small_talk" for r in st_rows]
    int_scored = [((i != UNKNOWN), s) for i, s in
                  (intent_matcher.best_match(r["text"]) for r in dev["interrupts"])]
    int_true = [r["interrupt"] == "yes" for r in dev["interrupts"]]

    tests = [
        ("Intent matching", intent_true, lambda t: [norm(p) for p in apply_threshold(intent_scored, t, UNKNOWN)],
         intent_matcher.THRESHOLD, BLUE),
        ("Question answering", qa_true, lambda t: apply_threshold(qa_scored, t, ""),
         qa_retrieval.THRESHOLD, ORANGE),
        ("Interrupting a question", int_true, lambda t: apply_threshold(int_scored, t, False),
         intent_matcher.INTERRUPT_THRESHOLD, AQUA),
        ("Small talk", st_true, lambda t: apply_threshold(st_scored, t, False),
         small_talk.THRESHOLD, YELLOW),
    ]


    # Figure 2: accuracy at each threshold, star = the threshold the bot uses.
    fig, ax = plt.subplots(figsize=(8, 4.6))
    for name, truth, predict, chosen, colour in tests:
        accs = [accuracy_score(truth, predict(t)) for t in THRESHOLDS]
        best = [t for t, a in zip(THRESHOLDS, accs) if a == max(accs)]
        chosen_acc = accuracy_score(truth, predict(chosen))
        print(f"{name} ({len(truth)} inputs): uses {chosen}, accuracy {chosen_acc:.3f}, best {best}")
        ax.plot(THRESHOLDS, [a * 100 for a in accs], color=colour, linewidth=2,
                marker="o", markersize=4, label=f"{name} (n={len(truth)})")
        ax.plot([chosen], [chosen_acc * 100], marker="*", markersize=16,
                color=colour, markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        
    ax.set_xlabel("Similarity threshold")
    ax.set_ylabel("Accuracy on development set (%)")
    ax.set_ylim(0, 102)
    ax.set_xticks(THRESHOLDS)
    ax.set_title("Accuracy at each threshold (star = threshold the chatbot uses)", loc="left", fontsize=11)
    ax.grid(color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", fontsize=8, frameon=False)
    save(fig, "fig_threshold_sweep.png")

    # Cost of interrupting errors: a lost answer costs more than a re-prompt (Lab 4 Task 11).
    print(f"\nInterrupting - cost (lost answer = {LOST_ANSWER_COST}, re-prompt = 1):")
    for t in THRESHOLDS:
        pred = apply_threshold(int_scored, t, False)
        fp = sum(p and not y for p, y in zip(pred, int_true))
        fn = sum(y and not p for p, y in zip(pred, int_true))
        print(f"  {t}: {fp} answers lost, {fn} re-prompts, cost {LOST_ANSWER_COST * fp + fn}")


# Test 5: question answering (held-out set)

# reciprocal rank
def reciprocal_rank(ranked, relevant):
    for position, d in enumerate(ranked, start=1):
        if d in relevant:
            return 1 / position
    return 0.0

# The top 10 stored questions for a test question, as a ranked list of ids.
def ranked_results(question, top=10):
    sims = qa_retrieval._model["index"].similarities(question)
    if sims is None:  # shares no words
        return []
    return list(np.argsort(-sims, kind="stable")[:top])

def test_qa(rows):
    heading("Test 5: Question answering (held-out set)")
    answers = qa_retrieval._model["answers"]
    system = []
    for r in rows:
        i, score = qa_retrieval.best_match(r["question"])
        system.append(answers[i] if i is not None and score >= qa_retrieval.THRESHOLD else "")
    reference = [r["expected"] for r in rows]

    # Accuracy
    accuracy = sum(s == ref for s, ref in zip(system, reference)) / len(rows)
    print(f"{len(answers)} question-answer pairs, {len(rows)} test questions")
    print(f"Accuracy: {accuracy:.3f}")

    o = Counter()
    for s, ref in zip(system, reference):
        if ref:
            o["correct" if s == ref else ("wrong" if s else "no_answer")] += 1
        else:
            o["rejected" if not s else "answered_anyway"] += 1
    n_ans, n_unans = sum(r != "" for r in reference), sum(r == "" for r in reference)
    print(f"Answerable ({n_ans}): {o['correct']} correct, {o['wrong']} wrong, {o['no_answer']} no answer")
    print(f"Unanswerable ({n_unans}): {o['rejected']} said don't know, {o['answered_anyway']} answered anyway")

    print("Errors (closest stored question, similarity):")
    for r, s in zip(rows, system):
        if s != r["expected"]:
            i, score = qa_retrieval.best_match(r["question"])
            closest = qa_retrieval._model["questions"][i] if i is not None else "nothing"
            print(f"  '{r['question']}': closest '{closest}' ({score:.2f})")

    # Mean Reciprocal Rank: a stored question is relevant if its answer is the expected one.
    answerable = [r for r in rows if r["expected"]]
    rr = [reciprocal_rank(ranked_results(r["question"]),
                          {j for j, a in enumerate(answers) if a == r["expected"]})
          for r in answerable]
    print(f"Mean Reciprocal Rank: {np.mean(rr):.3f}")


    # Figure 3: stacked bar chart of the outcomes
    bars = [[("Correct", o["correct"], BLUE), ("Wrong answer", o["wrong"], ORANGE),
             ("No answer given", o["no_answer"], YELLOW)],
            [("Correct", o["rejected"], BLUE), ("Wrong answer", o["answered_anyway"], ORANGE)]]
    fig, ax = plt.subplots(figsize=(8, 2.6))
    for y, parts in enumerate(bars):
        total, left = sum(v for _, v, _ in parts), 0
        for label, v, colour in parts:
            if v:
                ax.barh(y, v / total * 100, left=left, color=colour, height=0.55,
                        edgecolor="white", linewidth=2)
                ax.text(left + v / total * 50, y, str(v), ha="center", va="center", fontsize=9,
                        color="white" if colour == BLUE else INK)
                left += v / total * 100
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (BLUE, ORANGE, YELLOW)]
    ax.legend(handles, ["Correct", "Wrong answer", "No answer given"], loc="upper center",
              bbox_to_anchor=(0.5, -0.45), ncol=3, frameon=False, fontsize=9)
    ax.set_yticks([0, 1], [f"Answerable\n({n_ans})", f"Should say\n'don't know' ({n_unans})"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of test questions (numbers in bars = questions)")
    ax.set_title(f"Question answering outcomes (held-out, {len(rows)} questions)", loc="left", fontsize=11)
    save(fig, "fig_qa_outcomes.png")


def main():
    OUT.mkdir(exist_ok=True)
    qa_retrieval.load_or_build()
    small_talk.load_or_build()
    intent_matcher.load_or_build()
    dev = {"intents": read("dev_intents.csv"), "qa": read("dev_qa.csv"),
           "interrupts": read("dev_interrupts.csv")}

    test_intent_routing(read("heldout_intents.csv")) # test 1
    scores = test_cross_validation()  # test 2
    test_statistics(scores)   # test 3
    test_thresholds(dev)   # test 4
    test_qa(read("heldout_qa.csv")) # test 5

if __name__ == "__main__":
    main()
