# slot_parser.py - reads booking details (date, time, number of people) out of free text

import re
from datetime import date, time, timedelta

import identity
import utils

INVALID = "invalid"  # parser result for e.g. "31/02" or "25pm"

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
WEEKDAY_ALIASES = {"tues": 1, "weds": 2, "thurs": 3}
MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "sep": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}
_MONTH_RE = "(" + "|".join(sorted(MONTHS, key=len, reverse=True)) + ")"
_DAY_RE = "(" + "|".join(WEEKDAYS + list(WEEKDAY_ALIASES)) + ")"
_NUM_RE = r"(\d{1,3}|" + "|".join(utils.NUMBER_WORDS) + ")"

def today():
    return date.today()

# Parsing slot values out of free text
# Python docs, re module: https://docs.python.org/3/library/re.html
# Python docs, datetime: https://docs.python.org/3/library/datetime.html

def parse_time(t, expecting=False):
    m = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if not 1 <= h <= 12 or mi > 59:
            return INVALID, m.span()
        return time(h % 12 + (12 if m.group(3) == "pm" else 0), mi), m.span()
    
    # 19:30, or 9:30 with no am/pm read as office hours
    m = re.search(r"\b(\d{1,2}):(\d{2})\b", t)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if h > 23 or mi > 59:
            return INVALID, m.span()
        return time(_office_hour(h), mi), m.span()
    m = re.search(r"\b(noon|midday)\b", t)
    if m:
        return time(12, 0), m.span()

    # "at 9" anywhere in a sentence, but not "at 9 people" or "at 9/12".
    m = re.search(r"\bat\s+(\d{1,2})\b(?!\s*(?:[:./-]|people|persons|person|adults|of us))", t)
    if m:
        h = int(m.group(1))
        if h > 23:
            return INVALID, m.span()
        return time(_office_hour(h), 0), m.span()
    
    # bare "7" / "at 8" - only when we've just asked for the time
    if expecting:
        m = re.fullmatch(r"\s*(?:at|about|around)?\s*(\d{1,2})\s*(?:o'?clock)?\s*", t)
        if m:
            h = int(m.group(1))
            if h > 23:
                return INVALID, m.span()
            return time(_office_hour(h), 0), m.span()
    return None, None


def _office_hour(h):
    return h + 12 if 1 <= h <= 7 else h

def _future_date(today, month, day, year=None):
    d = date(year or today.year, month, day)
    if year is None and d < today:
        d = date(today.year + 1, month, day)
    return d

def parse_date(t, expecting=False):
    now = today()
    simple = [
        (r"\bday after tomorrow\b", 2),
        (r"\b(today|tonight)\b", 0),
        (r"\btomorrow\b", 1),
    ]
    for pattern, days in simple:
        m = re.search(pattern, t)
        if m:
            return now + timedelta(days=days), m.span()

    # next and this friday
    m = re.search(rf"\b(next\s+|this\s+)?{_DAY_RE}\b", t)
    if m:
        word = m.group(2)
        wd = WEEKDAYS.index(word) if word in WEEKDAYS else WEEKDAY_ALIASES[word]
        ahead = (wd - now.weekday()) % 7
        if ahead == 0 and m.group(1) and m.group(1).strip() == "next":
            ahead = 7
        return now + timedelta(days=ahead), m.span()

    try:
        # 12/11, 12-11-2026
        m = re.search(r"\b(\d{1,2})[/-](\d{1,2})(?:[/-](\d{4}|\d{2}))?\b", t)
        if m:
            year = int(m.group(3)) if m.group(3) else None
            if year and year < 100:
                year += 2000
            return _future_date(now, int(m.group(2)), int(m.group(1)), year), m.span()
        
        # 12th november, 12 of nov 2026
        m = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTH_RE}\b(?:\s+(\d{{4}}))?", t)
        if m:
            year = int(m.group(3)) if m.group(3) else None
            return _future_date(now, MONTHS[m.group(2)], int(m.group(1)), year), m.span()
        
        # november 12th, nov 12 2026
        m = re.search(rf"\b{_MONTH_RE}\s+(\d{{1,2}})(?:st|nd|rd|th)?\b(?:,?\s+(\d{{4}}))?", t)
        if m:
            year = int(m.group(3)) if m.group(3) else None
            return _future_date(now, MONTHS[m.group(1)], int(m.group(2)), year), m.span()
        
        # the 14th this month, or next month if passed
        m = re.search(r"\bthe\s+(\d{1,2})(?:st|nd|rd|th)\b", t)
        if m:
            day = int(m.group(1))
            d = date(now.year, now.month, day)
            if d < now:
                d = date(now.year + (now.month == 12), now.month % 12 + 1, day)
            return d, m.span()
        
    except ValueError:
        return INVALID, m.span()
    return None, None

def parse_people(t, expecting=False):
    m = re.search(rf"\b(?:for|group of)\s+{_NUM_RE}\b", t) \
        or re.search(rf"\b{_NUM_RE}\s+(?:people|persons|person|adults|of us)\b", t)
    if m:
        return utils.word_to_number(m.group(1)), m.span()
    if expecting:
        n = utils.parse_number(t)
        if n is not None:
            return n, None
    return None, None

_PARSERS = [("time", parse_time), ("date", parse_date), ("people", parse_people)]


# Every message is searched for all slots, so one sentence can fill several.
def extract_slots(text, expecting=None):
    """Returns (found {slot: value}, errors {slot: error key})."""
    t = text.lower()
    found, errors = {}, {}
    for slot, parser in _PARSERS:
        value, span = parser(t, expecting == slot)
        if value is None:
            continue
        if span:
            t = t[:span[0]] + " " * (span[1] - span[0]) + t[span[1]:]
        if value == INVALID:
            errors[slot] = f"{slot}_invalid"
        else:
            found[slot] = value
    if expecting == "name":
        name = identity.extract_name(text) or identity.bare_name(text)
        if name:
            found["name"] = name
    return found, errors
