# booking_store.py - opening hours, saved bookings and availability checks

import json
from datetime import date, datetime, timedelta
from pathlib import Path

import retrieval
from slot_parser import WEEKDAYS

BASE_DIR = Path(__file__).resolve().parent
AVAILABILITY_PATH = BASE_DIR / "data" / "availability.csv"
BOOKINGS_PATH = BASE_DIR / "data" / "bookings.json"

SLOT_MINUTES = 30

_availability = {}
# Opening hours
def load():
    """Load opening hours and max people per slot from data/availability.csv."""
    global _availability
    _availability = {}
    for row in retrieval.read_csv(AVAILABILITY_PATH):
        day = WEEKDAYS.index(row["day"].lower())
        _availability[day] = {
            "first": _hhmm(row.get("first_booking")),
            "last": _hhmm(row.get("last_booking")),
            "max_people": int(row.get("max_people") or 0),
        }

def _hhmm(text):
    return datetime.strptime(text, "%H:%M").time() if text else None

def hours(d):
    """{"first", "last", "max_people"} for the weekday of date d."""
    return _availability[d.weekday()]

def is_open(d):
    day = _availability.get(d.weekday())
    return bool(day and day["first"] and day["max_people"])

# Saved bookings (data/bookings.json, created at runtime)
def load_bookings():
    if not BOOKINGS_PATH.exists():
        return []
    with open(BOOKINGS_PATH, encoding="utf-8") as f:
        return json.load(f)

def save_bookings(bookings):
    BOOKINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(BOOKINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(bookings, f, indent=2) 

def from_store(entry):
    """JSON entry -> booking with real date/time objects."""
    return {
        "ref": entry["ref"],
        "name": entry["name"],
        "date": date.fromisoformat(entry["date"]),
        "time": _hhmm(entry["time"]),
        "people": entry["people"],
    }

def to_store(ref, name, slots):
    return {
        "ref": ref,
        "name": name,
        "date": slots["date"].isoformat(),
        "time": slots["time"].strftime("%H:%M"),
        "people": slots["people"],
    }

# Availability
def _slot_times(d):
    h = hours(d)
    t = datetime.combine(d, h["first"])
    end = datetime.combine(d, h["last"])
    while t <= end:
        yield t.time()
        t += timedelta(minutes=SLOT_MINUTES)

def _people_booked(d, t, ignore_ref=None):
    return sum(
        b["people"] for b in map(from_store, load_bookings())
        if b["date"] == d and b["time"] == t and b["ref"] != ignore_ref
    )

def check_availability(slots, ignore_ref=None):
    """(ok, up to 3 nearest free times)."""
    d, t, size = slots["date"], slots["time"], slots["people"]
    capacity = hours(d)["max_people"]

    if _people_booked(d, t, ignore_ref) + size <= capacity:
        return True, []
    
    minutes = lambda x: x.hour * 60 + x.minute
    free = [s for s in _slot_times(d) if s != t and _people_booked(d, s, ignore_ref) + size <= capacity]
    free.sort(key=lambda s: abs(minutes(s) - minutes(t)))

    return False, sorted(free[:3])
