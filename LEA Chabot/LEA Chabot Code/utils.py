# utils.py - small rule-based parsers shared by several modules

import re

YES = {"yes", "y", "yeah", "yep", "yup", "sure", "ok", "okay", "confirm",
       "correct", "please", "definitely", "absolutely", "go"}
NO = {"no", "n", "nope", "nah", "not", "don't", "dont", "none", "wrong"}

NUMBER_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
# Only for picking from a list ("the second one"), not for counting people.
ORDINAL_WORDS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5}

def words(text):
    return re.findall(r"[a-z']+", text.lower())

# Yes/no answers and numbers parsing
def yes_no(text):
    w = set(words(text))
    yes, no = bool(w & YES), bool(w & NO)
    if yes == no:
        return None
    return yes

def word_to_number(token):
    return int(token) if token.isdigit() else NUMBER_WORDS.get(token)

def parse_number(text):
    """First number in the text, as digits or a word ('four', 'second')."""
    m = re.search(r"\d+", text)
    if m:
        return int(m.group())
    for w in words(text):
        if w in NUMBER_WORDS or w in ORDINAL_WORDS:
            return NUMBER_WORDS.get(w) or ORDINAL_WORDS[w]
    return None
