# identity.py - name detection

import re

import nltk
from nltk.corpus import wordnet

import intent_matcher
import preprocessing
import responses_nlg
import utils

_WORD = r"[A-Za-z][A-Za-z'\-]*"
_ONE_OR_TWO = rf"({_WORD}(?:\s+{_WORD})?)"

# Python docs, regular expression module: https://docs.python.org/3/library/re.html
#  Explicit whatever follows is a name.
EXPLICIT_PATTERNS = [
    re.compile(rf"\bmy name(?:'s|\s+is)\s+{_ONE_OR_TWO}", re.I),
    re.compile(rf"\b(?:call me|i'm called|i am called|the name's)\s+{_ONE_OR_TWO}", re.I),
]
# Ambiguous to fix "I'm Max" and "I'm hungry"
SELF_PATTERNS = [
    re.compile(rf"\bi(?:'m|\s+am)\s+{_ONE_OR_TWO}", re.I),
]

NOT_NAME_WORDS = preprocessing.ALL_STOP_WORDS | {
    "fine", "good", "great", "ok", "okay", "well", "tired", "hungry", "sorry",
    "sure", "happy", "sad", "bored", "busy", "back", "here", "looking",
    "trying", "wondering", "just", "really", "please", "thanks", "thank",
    "hello", "hi", "hey", "yes", "no", "yeah", "nope", "not", "also",
}
# Words that end a name after "my name is"
CONNECTORS = {"and", "but", "so", "please", "thanks", "thank", "i", "i'm", "im",
              "can", "could", "would", "want", "need", "to", "from", "by", "btw"}

# Penn Treebank tag set: https://www.ling.upenn.edu/courses/Fall_2003/ling001/penn_treebank_pos.html
# Tags that mean "not a name"
NON_NAME_TAGS = {"RB", "RBR", "VB", "VBG", "VBN", "VBD",
                 "IN", "DT", "PRP", "CC", "TO", "MD", "CD"}

# Intents a plain name can match, any other intent means it isn't a name.
NAME_INTENTS = {intent_matcher.NAME_STATEMENT, intent_matcher.NAME_QUERY, intent_matcher.UNKNOWN}

def _capitalise(word):
    return word.capitalize() if word.islower() or word.isupper() else word

def _clean(raw, stop_words):
    """Keep up to two words, stopping at a non-name word ("max and ...")."""
    kept = []
    for w in raw.split():
        if w.lower() in stop_words:
            break
        kept.append(_capitalise(w))
    return " ".join(kept) or None

# Penn tags instead of the universal tagset, to tell adjectives/verbs apart.
def _pos_tag_of(text, word):
    """Penn tag of `word` in `text`, or None if the tagger is missing."""
    try:
        tagged = nltk.pos_tag(nltk.word_tokenize(text))
    except LookupError:
        return None
    for w, tag in tagged:
        if w.lower() == word.lower():
            return tag
    return None

# True if WordNet knows the word as an adjective or adverb
# NLTK docs, WordNet interface https://www.nltk.org/howto/wordnet.html
def _is_describing_word(word):
    return any(s.pos() in ("a", "s", "r") for s in wordnet.synsets(word.lower()))

# Detects name statements
def extract_name(text):
    """Original text -> name (or None)."""
    for pattern in EXPLICIT_PATTERNS:
        m = pattern.search(text)
        if m:
            name = _clean(m.group(1), CONNECTORS)
            if name:
                return name
    for pattern in SELF_PATTERNS:
        m = pattern.search(text)
        if m:
            first = m.group(1).split()[0]
            if (first.lower() in NOT_NAME_WORDS or _is_describing_word(first)
                    or _pos_tag_of(text, first) in NON_NAME_TAGS):
                continue
            name = _clean(m.group(1), NOT_NAME_WORDS)
            if name:
                return name
    return None

def bare_name(text):
    """A one- or two-word reply to "what should I call you?", unless it's another intent."""
    intent, _score = intent_matcher.match(text)
    if intent not in NAME_INTENTS:
        return None
    text = re.sub(r"^\s*(it'?s|it is|this is)\s+", "", text.strip(), flags=re.I)  # [1]
    words = text.rstrip(".!").split()
    if 1 <= len(words) <= 2 and all(re.fullmatch(_WORD, w) for w in words) \
            and words[0].lower() not in NOT_NAME_WORDS:
        return " ".join(_capitalise(w) for w in words)
    return None

# Handlers for  by dialogue manager -

def handle_statement(text, state):
    """Reply to a name statement/query, or None if it isn't about names ("I am hungry")."""
    name = extract_name(text)
    if not name:
        # Questions like "what's my name?" are queries.
        if "?" in text or re.search(r"\b(what|who)\b", text, re.I):
            return handle_query(state)
        if not re.search(r"\b(name|call me|called)\b", text, re.I):
            return None
        state["pending"] = "ask_name"
        return responses_nlg.NAME_NOT_UNDERSTOOD
    return _set_name(name, state)

def handle_query(state):
    if state.get("name"):
        return responses_nlg.name_known(state["name"])
    state["pending"] = "ask_name"
    return responses_nlg.ASK_NAME

def answer_ask_name(text, state):
    """Pending 'ask_name'. None if no name could be found."""
    name = extract_name(text) or bare_name(text)
    if not name:
        return None
    state["pending"] = None
    return _set_name(name, state)

def answer_name_change(text, state):
    """Pending 'confirm_name_change'. None if not a yes/no."""
    answer = utils.yes_no(text)
    if answer is None:
        return None
    state["pending"] = None
    new_name = state.pop("new_name", None)
    if answer and new_name:
        state["name"] = new_name
        return responses_nlg.name_changed(new_name)
    return responses_nlg.name_kept(state["name"])

# Stores the name in state confirming first if different one is known
def _set_name(name, state):
    old = state.get("name")
    if old and old.lower() != name.lower():
        state["pending"] = "confirm_name_change"
        state["new_name"] = name
        return responses_nlg.confirm_name_change(old, name)
    if old:
        return responses_nlg.name_already_known(old)
    state["name"] = name
    return responses_nlg.name_stored(name)
