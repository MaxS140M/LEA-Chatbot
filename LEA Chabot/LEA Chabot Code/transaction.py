# transaction.py - the booking conversation (parsing in slot_parser.py, storage in booking_store.py)

from datetime import datetime, timedelta

import booking_store
import intent_matcher
import qa_retrieval
import responses_nlg
import utils
from booking_store import SLOT_MINUTES
from intent_matcher import (CANCEL_BOOKING, CHANGE_BOOKING, GOODBYE, HELP, NAME_QUERY,
                            QUESTION, VIEW_BOOKING)
from slot_parser import extract_slots, today

SLOTS = ["date", "time", "people", "name"]
MAX_PEOPLE = 10
MAX_DAYS_AHEAD = 90
STOP_WORDS_IN_BOOKING = {"cancel", "stop", "quit", "never mind", "nevermind", "forget it"}

# Validation: checks the date, time and number of people
def _validate(slot, value, slots):
    now = today()
    if slot == "date":
        if value < now:
            return responses_nlg.SLOT_ERRORS["date_past"]
        if value > now + timedelta(days=MAX_DAYS_AHEAD):
            return responses_nlg.SLOT_ERRORS["date_far"].format(days=MAX_DAYS_AHEAD)
        if not booking_store.is_open(value):
            return responses_nlg.closed_on(value)
        
    if slot == "time":
        if value.minute % SLOT_MINUTES:
            return responses_nlg.SLOT_ERRORS["not_on_slot"]
        d = slots.get("date")
        if d and booking_store.is_open(d):
            hours = booking_store.hours(d)
            if not hours["first"] <= value <= hours["last"]:
                return responses_nlg.outside_hours(d, hours["first"], hours["last"])
            if d == now and value <= datetime.now().time():
                return responses_nlg.SLOT_ERRORS["time_past"]
            
    if slot == "people" and not 1 <= value <= MAX_PEOPLE:
        return responses_nlg.SLOT_ERRORS["too_many_people"].format(max=MAX_PEOPLE)
    return None

# The booking frame
def _next_missing(state):
    slots = state["booking"]["slots"]
    for slot in SLOTS:
        if slot == "name" and state.get("name"):
            continue
        if slot not in slots:
            return slot
    return None

# Implicit confirmation as slots are filled ("Got it - Friday 6 November.").
def _apply(found, errors, state):
    slots = state["booking"]["slots"]
    accepted, notes = {}, []
    for slot in SLOTS:  # date before time, so time is checked against the new date
        if slot in errors:
            notes.append(responses_nlg.SLOT_ERRORS[errors[slot]])
        elif slot in found:
            error = _validate(slot, found[slot], {**slots, **accepted})
            if error:
                notes.append(error)
            else:
                accepted[slot] = found[slot]

    # a new date can make an earlier time invalid
    if "date" in accepted and "time" in slots and "time" not in accepted:
        error = _validate("time", slots["time"], {**slots, **accepted})
        if error:
            del slots["time"]
            notes.append(error)
    slots.update(accepted)
    if "name" in accepted:
        state["name"] = accepted["name"]
    if accepted:
        notes.insert(0, responses_nlg.acknowledge(accepted))
    return notes

# Explicit confirmation of the whole booking before saving.
def _advance(state, notes):
    draft = state["booking"]
    slots = draft["slots"]
    if all(k in slots for k in ("date", "time", "people")):
        ok, alternatives = booking_store.check_availability(slots, draft["editing_ref"])
        if not ok:
            notes.append(responses_nlg.no_availability(slots["date"], slots["time"],
                                                   slots["people"], alternatives))
            del slots["time"]

    missing = _next_missing(state)
    if missing:
        draft["stage"] = "collect"
        notes.append(responses_nlg.SLOT_PROMPTS[missing])

    else:
        draft["stage"] = "confirm"
        notes.append(responses_nlg.booking_summary(slots, _booking_name(state)))
    return "\n".join(notes)


def _booking_name(state):
    return state["booking"]["slots"].get("name") or state.get("name")

def current_prompt(state):
    draft = state.get("booking")
    if draft is None:
        return ""
    if draft["stage"] == "confirm":
        return responses_nlg.booking_summary(draft["slots"], _booking_name(state))
    if draft["stage"] == "change_which":
        return responses_nlg.CHANGE_WHICH
    return responses_nlg.SLOT_PROMPTS[_next_missing(state)]


# Frame-based slot filling state["booking"] holds the slots, stage and ref being edited.
# Jurafsky & Martin, Speech and Language Processing (3rd ed. draft) https://web.stanford.edu/~jurafsky/slp3/

def start(text, state):
    """'book' intent: start a frame and fill whatever the message already says."""
    state["booking"] = {"slots": {}, "stage": "collect", "editing_ref": None}
    found, errors = extract_slots(text)
    return _advance(state, [responses_nlg.BOOKING_START] + _apply(found, errors, state))

# state machine: the frame's "stage" decides what the input is treated as
def continue_booking(text, state):
    """Any input while a booking frame is open."""
    draft = state["booking"]
    # --- breaking out of the flow ---
    if text.lower().strip(" .!") in STOP_WORDS_IN_BOOKING:
        return _abandon(state)
    intent, score = intent_matcher.best_match(text)
    if score >= intent_matcher.INTERRUPT_THRESHOLD:
        if intent == CANCEL_BOOKING:
            return _abandon(state)
        if intent == GOODBYE:
            state["pending"] = "confirm_exit"
            return responses_nlg.CONFIRM_EXIT_MID_BOOKING
        if intent == HELP:
            return responses_nlg.BOOKING_HELP + "\n" + current_prompt(state)

    # should chatbot book it
    if draft["stage"] == "confirm":
        found, errors = extract_slots(text)
        if found or errors:  # "no, make it 8pm"
            return _advance(state, _apply(found, errors, state))
        answer = utils.yes_no(text)
        if answer:
            return _save(state)
        if answer is False:
            draft["stage"] = "change_which"
            return responses_nlg.CHANGE_WHICH
        return responses_nlg.YES_NO_REPROMPT + "\n" + current_prompt(state)

    # handling changes to specific slots
    if draft["stage"] == "change_which":
        found, errors = extract_slots(text)
        if found or errors:  # "8pm instead"
            return _advance(state, _apply(found, errors, state))
        slot = _slot_named_in(text)
        if slot:
            draft["slots"].pop(slot, None)
            if slot == "name":
                state["name"] = None
            return _advance(state, [])
        if utils.yes_no(text) is False or "nothing" in text.lower():
            draft["stage"] = "confirm"
            return current_prompt(state)
        return responses_nlg.CHANGE_WHICH_REPROMPT

    # collecting missing slots from the user
    expecting = _next_missing(state)
    found, errors = extract_slots(text, expecting)
    if not found and not errors:
        side_reply = _side_question(text, state)
        if side_reply:
            return side_reply + "\n" + responses_nlg.SLOT_PROMPTS[expecting]
        return responses_nlg.SLOT_NOT_UNDERSTOOD[expecting] + " " + responses_nlg.SLOT_PROMPTS[expecting]
    return _advance(state, _apply(found, errors, state))


# Answers side questions mid-booking, then repeats the booking question.
def _side_question(text, state):
    intent, _score = intent_matcher.match(text)
    if intent == QUESTION:
        answer, _score = qa_retrieval.answer(text)
        return answer
    if intent == NAME_QUERY:
        if state.get("name"):
            return responses_nlg.name_known(state["name"])
        return responses_nlg.NAME_UNKNOWN_MID_BOOKING
    return None

def _slot_named_in(text):
    w = set(utils.words(text))
    if w & {"date", "day"}:
        return "date"
    if w & {"time", "hour"}:
        return "time"
    if w & {"people", "number", "many"}:
        return "people"
    if w & {"name"}:
        return "name"
    return None

def _abandon(state):
    editing = state["booking"]["editing_ref"]
    state["booking"] = None
    return responses_nlg.CHANGE_ABANDONED if editing else responses_nlg.BOOKING_ABANDONED

def _save(state):
    draft = state["booking"]
    bookings = booking_store.load_bookings()
    name = _booking_name(state)
    if draft["editing_ref"]:
        ref = draft["editing_ref"]
        bookings = [booking_store.to_store(ref, name, draft["slots"]) if b["ref"] == ref else b for b in bookings]
        reply = responses_nlg.booking_updated(ref)
    else:
        ref = max((b["ref"] for b in bookings), default=1000) + 1
        bookings.append(booking_store.to_store(ref, name, draft["slots"]))
        reply = responses_nlg.booking_confirmed(ref, name)
    booking_store.save_bookings(bookings)
    state["booking"] = None
    return reply

# View / change / cancel
def _user_bookings(state):
    now = today()
    mine = [
        booking_store.from_store(b) for b in booking_store.load_bookings()
        if b["name"].lower() == state["name"].lower()
    ]
    return sorted((b for b in mine if b["date"] >= now), key=lambda b: (b["date"], b["time"]))

def _need_name(state, resume_intent):
    """Bookings are looked up by name - ask for it, then carry on."""
    state["pending"] = "ask_name"
    state["resume"] = resume_intent
    return responses_nlg.NEED_NAME_FOR_BOOKINGS

def view(state):
    if not state.get("name"):
        return _need_name(state, VIEW_BOOKING)
    bookings = _user_bookings(state)
    return responses_nlg.bookings_list(bookings) if bookings else responses_nlg.NO_BOOKINGS

def cancel(state):
    return _pick_booking(state, "cancel", CANCEL_BOOKING)

def change(state):
    return _pick_booking(state, "change", CHANGE_BOOKING)

def _pick_booking(state, action, intent):
    if not state.get("name"):
        return _need_name(state, intent)
    bookings = _user_bookings(state)
    if not bookings:
        return responses_nlg.NO_BOOKINGS
    if len(bookings) == 1:
        return _select(state, bookings[0], action)
    state["pending"] = "choose_booking"
    state["booking_action"] = action
    state["candidates"] = [b["ref"] for b in bookings]
    return responses_nlg.choose_booking(bookings, action)

def _select(state, booking, action):
    if action == "cancel":
        state["pending"] = "confirm_cancel"
        state["selected_ref"] = booking["ref"]
        return responses_nlg.confirm_cancel(booking)
    state["pending"] = None
    state["booking"] = {
        "slots": {k: booking[k] for k in ("date", "time", "people", "name")},
        "stage": "change_which",
        "editing_ref": booking["ref"],
    }
    return responses_nlg.change_which(booking)

def answer_choose_booking(text, state):
    """Pending 'choose_booking'. None if no valid number was given."""
    if utils.yes_no(text) is False:
        state["pending"] = None
        return responses_nlg.LEFT_AS_IS
    refs = state.get("candidates", [])
    n = utils.parse_number(text)
    if n is None:
        return None
    # accept either the list number or the booking reference itself
    if n in refs:
        ref = n
    elif 1 <= n <= len(refs):
        ref = refs[n - 1]
    else:
        return None
    state["pending"] = None
    booking = next(b for b in _user_bookings(state) if b["ref"] == ref)
    return _select(state, booking, state.pop("booking_action"))

def answer_confirm_cancel(text, state):
    answer = utils.yes_no(text)
    if answer is None:
        return None
    state["pending"] = None
    ref = state.pop("selected_ref")
    if not answer:
        return responses_nlg.LEFT_AS_IS
    booking_store.save_bookings([b for b in booking_store.load_bookings() if b["ref"] != ref])
    return responses_nlg.cancelled(ref)
