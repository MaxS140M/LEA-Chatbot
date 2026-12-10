# responses_nlg.py - all fixed text the bot says (natural language generation)
import random

BOT_PREFIX = "Estate Agent Bot: "
USER_PROMPT = "You: "
ESTATE_AGENCY = "London Estate Agency"

#random phrasing
def pick(options):
    return random.choice(options)

# Templates are gap-filled with the user's name / booking details.
def _with_name(text, name):
    return text.format(name=f", {name}" if name else "")

# date and time formatting
def fmt_date(d):
    return f"{d:%A} {d.day} {d:%B}"

def fmt_time(t):
    hour = t.hour % 12 or 12
    return f"{hour}:{t.minute:02d}{'am' if t.hour < 12 else 'pm'}" 

def fmt_people(n):
    return f"{n} {'person' if n == 1 else 'people'}"

# Start / help 
WELCOME = (
    f"Hi! I'm the {ESTATE_AGENCY} booking assistant. I can:\n"
    "  - book, view, change or cancel a viewing  (try: 'viewing for 2 on Friday at 7pm')\n"
    "  - answer questions about the estate agency  (try: 'when are you open?')\n"
    "  - answer general questions\n"
    "  - have a quick chat (try: 'how are you?')\n"
    "Type 'help' at any time, or 'bye' to leave."
)
HELP = (
    "Here's what I can do:\n"
    "  - 'book a viewing' - or say it all at once: 'viewing for 4 tomorrow at 6pm'\n"
    "  - 'show my viewings' / 'change my viewing' / 'cancel my viewing'\n"
    "  - ask a question, e.g. 'do you charge tenant fees?'\n"
    "  - 'my name is ...' and I'll remember it\n"
    "  - 'bye' to leave"
)
EMPTY_INPUT = [
    "I didn't catch anything there - type a message, or 'help' to see what I can do.",
    "Looks like that was empty. Try 'help' if you're not sure what to say.",
]

# greeting and goodbye
def greeting(name=None):
    return _with_name(pick([
        "Hello{name}! How can I help?",
        "Hi{name}! What can I do for you?",
        "Hey{name}! Fancy booking a viewing, or got a question?",
    ]), name)

def goodbye(name=None):
    return _with_name(pick([
        "Goodbye{name}! Have a great day.",
        "Bye{name}, see you next time!",
        "Take care{name}!",
    ]), name)

CONFIRM_EXIT_MID_BOOKING = (
    "You're in the middle of a booking - if you leave now it won't be saved. "
    "Leave anyway? (yes/no)"
)
STAY = "No problem, let's carry on."

#  Small talk follow-ups (main small-talk replies are in data/small_talk.csv)
FOLLOWUP_POSITIVE = [
    "Glad to hear it! Anything I can help with?",
    "Nice! What can I do for you?",
]
FOLLOWUP_NEGATIVE = [
    "Sorry to hear that. Maybe finding a new place would cheer you up - want me to book a viewing?",
    "Ah, sorry about that. Let me know if there's anything I can do.",
]

# Names 
def name_stored(name):
    return pick([f"Nice to meet you, {name}!", f"Great, I'll call you {name}."])

def name_known(name):
    return f"Your name is {name}."

def name_already_known(name):
    return f"I know - hi again, {name}!"

def confirm_name_change(old, new):
    return f"I have your name as {old}. Change it to {new}? (yes/no)"

def name_changed(name):
    return f"Done - I'll call you {name} from now on."

def name_kept(name):
    return f"Okay, I'll keep calling you {name}."

ASK_NAME = "I don't know your name yet, what should I call you?"
NAME_NOT_UNDERSTOOD = "Sorry, I didn't catch your name. What should I call you?"
NAME_UNKNOWN_MID_BOOKING = "I don't have your name yet, I'll ask for it before I book."
NEED_NAME_FOR_BOOKINGS = "I look bookings up by name, what name are they under?"

# Booking
BOOKING_START = "Sure, let's book you a viewing. (Say 'cancel' at any point to stop.)"

SLOT_PROMPTS = {
    "date": "What day would you like? (e.g. 'tomorrow', 'Friday', '12/11')",
    "time": "What time? (e.g. '7pm' or '19:30')",
    "people": "How many people will be coming to the viewing?",
    "name": "And what name should the booking be under?",
}
SLOT_NOT_UNDERSTOOD = {
    "date": "Sorry, I couldn't find a date in that.",
    "time": "Sorry, I couldn't find a time in that.",
    "people": "Sorry, I need a number.",
    "name": "Sorry, I didn't catch the name.",
}
SLOT_ERRORS = {
    "date_invalid": "That date doesn't exist.",
    "date_past": "That date has already passed.",
    "date_far": "I can only take bookings up to {days} days ahead.",
    "time_invalid": "That doesn't look like a real time.",
    "time_past": "That time has already passed today.",
    "not_on_slot": "Viewings start on the hour or half hour (e.g. 7:00 or 7:30).",
    "too_many_people": "I can book for 1 to {max} people, for bigger groups please call the office.",
}

# Booking errors and availability
def closed_on(d):
    return f"Sorry, we're closed on {d:%A}s."

def outside_hours(d, first, last):
    return (f"On {d:%A}s the first booking is {fmt_time(first)} "
            f"and the last is {fmt_time(last)}.")

def acknowledge(slots):
    parts = []
    if "date" in slots:
        parts.append(fmt_date(slots["date"]))
    if "time" in slots:
        parts.append(fmt_time(slots["time"]))
    if "people" in slots:
        parts.append(fmt_people(slots["people"]))
    if "name" in slots:
        parts.append(f"under {slots['name']}")
    return "Got it - " + ", ".join(parts) + "."

def no_availability(d, t, size, alternatives):

    text = f"Sorry, there are no viewing slots for {fmt_people(size)} at {fmt_time(t)} on {fmt_date(d)}."
    # say what's full and what's possible.
    if alternatives:
        text += " We do have slots at " + ", ".join(fmt_time(a) for a in alternatives) + "."
    else:
        text += " We're fully booked that day - you could pick another time or day."
    return text

def booking_summary(slots, name):
    return (f"So that's a viewing for {fmt_people(slots['people'])} on "
            f"{fmt_date(slots['date'])} at {fmt_time(slots['time'])}, under {name}. "
            "Shall I book it? (yes/no)")

def booking_confirmed(ref, name=None):
    return _with_name(f"Booked{{name}}! Your reference is #{ref}. See you then!", name)

def booking_updated(ref):
    return f"Done - booking #{ref} has been updated."

BOOKING_HELP = "We're making a booking - answer the question below, or say 'cancel' to stop."
BOOKING_ABANDONED = "Okay, I've stopped that booking. Nothing was saved."
CHANGE_ABANDONED = "Okay, I've left your booking as it was."
CHANGE_WHICH = "What would you like to change - the day, time or number of people? (or say 'cancel')"
CHANGE_WHICH_REPROMPT = "Sorry - should I change the day, the time, or the number of people?"

def change_which(booking):
    return (f"Booking #{booking['ref']}: {fmt_people(booking['people'])} on "
            f"{fmt_date(booking['date'])} at {fmt_time(booking['time'])}.\n" + CHANGE_WHICH)

# viewing and cancelling
def _booking_line(i, b):
    return (f"  {i}. #{b['ref']} - {fmt_people(b['people'])}, "
            f"{fmt_date(b['date'])} at {fmt_time(b['time'])}")

def bookings_list(bookings):
    return "\n".join(["Your upcoming bookings:"] +
                     [_booking_line(i, b) for i, b in enumerate(bookings, start=1)])

def choose_booking(bookings, action):
    return bookings_list(bookings) + f"\nWhich one would you like to {action}? (give the number)"

NO_BOOKINGS = "You don't have any upcoming bookings. Say 'book a viewing' to make one."

def confirm_cancel(booking):
    return (f"Cancel booking #{booking['ref']} ({fmt_people(booking['people'])}, "
            f"{fmt_date(booking['date'])} at {fmt_time(booking['time'])})? (yes/no)")

def cancelled(ref):
    return f"Done - booking #{ref} is cancelled."

LEFT_AS_IS = "Okay, I've left it as it is."

# Yes no, re-prompts & fallback

YES_NO_REPROMPT = "Sorry, was that a yes or a no?"

# what to say when the answer to a pending question wasn't understood.
REPROMPTS = {
    "confirm_exit": YES_NO_REPROMPT,
    "ask_name": NAME_NOT_UNDERSTOOD,
    "confirm_name_change": YES_NO_REPROMPT,
    "choose_booking": "Please give the number from the list, or say 'no' to leave them as they are.",
    "confirm_cancel": YES_NO_REPROMPT,
}
NO_ANSWER = [
    "Sorry, I don't know the answer to that one.",
    "I couldn't find an answer to that - try rephrasing?",
]
FALLBACK = [
    "Sorry, I didn't understand that. Type 'help' to see what I can do.",
    "I'm not sure what you mean - could you rephrase? ('help' lists what I can do)",
]
