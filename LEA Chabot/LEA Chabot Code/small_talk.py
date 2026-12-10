# small_talk.py - small talk

from pathlib import Path

import preprocessing
import responses_nlg
import retrieval
import utils

BASE_DIR = Path(__file__).resolve().parent
# Rows are topic,kind,text where kind is "prompt" or "response"
DATA_PATH = BASE_DIR / "data" / "small_talk.csv"
MODEL_PATH = BASE_DIR / "models" / "small_talk.pkl"

# Set from evaluation/evaluate.py, Test 4
THRESHOLD = 0.3

# Topics whose response asks the user something back -> wait for their answer
FOLLOW_UP_TOPICS = {"how_are_you"}

POSITIVE = {"good", "great", "fine", "well", "ok", "okay", "alright", "amazing",
            "fantastic", "brilliant", "happy", "excellent", "decent", "lovely"}
NEGATIVE = {"bad", "awful", "terrible", "sad", "tired", "rough", "stressed",
            "ill", "sick", "rubbish", "meh", "horrible", "exhausted", "poorly"}

_model = None

def _rows():
    return [r for r in retrieval.read_csv(DATA_PATH) if r.get("topic") and r.get("text")]

def load_prompts():
    return [r["text"] for r in _rows() if r.get("kind") == "prompt"]

# Prompts are matched with the same TF-IDF retrieval as QA
def _build():
    prompts, topics, replies = [], [], {}
    for r in _rows():
        if r.get("kind") == "prompt":
            prompts.append(r["text"])
            topics.append(r["topic"])
        elif r.get("kind") == "response":
            replies.setdefault(r["topic"], []).append(r["text"])
    index = retrieval.TfidfIndex(preprocessing.preprocess, penalise_unknown=True).fit(prompts)
    return {"index": index, "topics": topics, "responses": replies}

def load_or_build(force=False):
    global _model
    _model = retrieval.load_or_build(MODEL_PATH, [DATA_PATH], _build, force)
    return _model

def best_match(text):
    """(topic, score) of the closest prompt, ignoring the threshold."""
    if _model is None:
        load_or_build()
    i, score = _model["index"].best(text)
    return (None, 0.0) if i is None else (_model["topics"][i], score)

# Replies with a random response for the matched smalltalk topic 
def respond(text, state, threshold=THRESHOLD):
    """A small-talk reply, or None if the input isn't small talk."""
    topic, score = best_match(text)
    if topic is None or score < threshold or topic not in _model["responses"]:
        return None
    if topic in FOLLOW_UP_TOPICS:
        state["pending"] = "small_talk_followup"
    return responses_nlg.pick(_model["responses"][topic])


# multi-turn exchange: "How are you?" -> "Good, you?" -> reply
def answer_followup(text, state):
    w = set(utils.words(text))
    mood = len(w & POSITIVE) - len(w & NEGATIVE)
    if w & preprocessing.NEGATIONS:
        mood = -mood
    if mood == 0:
        return None
    state["pending"] = None
    return responses_nlg.pick(responses_nlg.FOLLOWUP_POSITIVE if mood > 0 else responses_nlg.FOLLOWUP_NEGATIVE)
