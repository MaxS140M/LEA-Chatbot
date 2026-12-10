# dialogue_manager.py - decides what to do with each user input
import identity
import intent_matcher
import qa_retrieval
import responses_nlg
import small_talk
import transaction
import utils

from intent_matcher import (BOOK, CANCEL_BOOKING, CHANGE_BOOKING, GOODBYE, GREETING, HELP,
                            NAME_QUERY, NAME_STATEMENT, QUESTION, UNKNOWN, VIEW_BOOKING)

def _answer_confirm_exit(text, state):
    answer = utils.yes_no(text)
    if answer is None:
        return None
    state["pending"] = None
    if answer:
        state["booking"] = None
        state["should_exit"] = True
        return responses_nlg.goodbye(state.get("name"))
    return responses_nlg.STAY + "\n" + transaction.current_prompt(state)

PENDING_HANDLERS = {
    "confirm_exit": _answer_confirm_exit,
    "ask_name": identity.answer_ask_name,
    "confirm_name_change": identity.answer_name_change,
    "small_talk_followup": small_talk.answer_followup,
    "choose_booking": transaction.answer_choose_booking,
    "confirm_cancel": transaction.answer_confirm_cancel,
}
NEVER_REDIRECT = {"confirm_exit"}        # leaving must be confirmed yes/no
SOFT_PENDING = {"small_talk_followup"}   # can be skipped if not answered

# state machine to handle user input and dispatch intents
def handle(user_input, state):
    """Process one user input, update state, return the bot's reply."""
    text = user_input.strip()

    if state["pending"]:
        return _handle_pending(text, state)
    if state["booking"] is not None:
        return transaction.continue_booking(text, state)

    intent = route(text)
    if intent == NAME_STATEMENT:
        return identity.handle_statement(text, state)
    name = identity.extract_name(text)
    if intent == BOOK and name and not state.get("name"):
        # "I'm Max, book a viewing": keep the name, then book
        state["name"] = name
        return responses_nlg.name_stored(name) + "\n" + _dispatch(intent, text, state)
    return _dispatch(intent, text, state)


# Regular expressions catch name statements before TF-IDF which scores them too low and bookings take priority
def route(text):
    """The intent the bot will act on (also used by evaluation/evaluate.py)."""
    intent, _score = intent_matcher.match(text)
    if intent != BOOK and identity.extract_name(text):
        return NAME_STATEMENT
    return intent


def _dispatch(intent, text, state):
    #fixed responses
    if intent == GREETING:
        return responses_nlg.greeting(state.get("name"))
    if intent == GOODBYE:
        state["should_exit"] = True
        return responses_nlg.goodbye(state.get("name"))
    if intent == HELP:
        return responses_nlg.HELP
    
    # identity-related intents
    if intent in (NAME_STATEMENT, NAME_QUERY):
        reply = identity.handle_statement(text, state)
        if reply:
            return reply
        intent = UNKNOWN

    # booking-related intents
    if intent == BOOK:
        return transaction.start(text, state)
    if intent == VIEW_BOOKING:
        return transaction.view(state)
    if intent == CHANGE_BOOKING:
        return transaction.change(state)
    if intent == CANCEL_BOOKING:
        return transaction.cancel(state)
    
    # question-related intents
    if intent == QUESTION:
        return _first_reply(text, state, [_qa, small_talk.respond]) or responses_nlg.pick(responses_nlg.NO_ANSWER)
    
    # small talk or unknown intents
    return _first_reply(text, state, [small_talk.respond, _qa]) or responses_nlg.pick(responses_nlg.FALLBACK)

def _qa(text, state):
    answer, _score = qa_retrieval.answer(text)
    return answer

def _first_reply(text, state, handlers):
    for handler in handlers:
        reply = handler(text, state)
        if reply:
            return reply
    return None

#Pending follow-up questions
def _handle_pending(text, state):
    pending = state["pending"]
    reply = PENDING_HANDLERS[pending](text, state)

    if reply is not None:
        if state["pending"] is None and state.get("resume"):
            reply += "\n" + _dispatch(state.pop("resume"), text, state)
        return reply

    # Not an answer - did they ask for something else instead?
    if pending not in NEVER_REDIRECT:
        intent, score = intent_matcher.best_match(text)
        if score >= intent_matcher.INTERRUPT_THRESHOLD and intent != UNKNOWN:
            state["pending"] = None
            state.pop("resume", None)
            return _dispatch(intent, text, state)

    if pending in SOFT_PENDING:
        # Not a small-talk answer, so treat it as a normal turn.
        state["pending"] = None
        return handle(text, state)
    return responses_nlg.REPROMPTS[pending]
