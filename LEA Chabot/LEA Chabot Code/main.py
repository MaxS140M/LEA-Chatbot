# main.py - entry point for the chatbot

import booking_store
import dialogue_manager
import intent_matcher
import qa_retrieval
import responses_nlg
import small_talk

def load_resources():
    """Let each module load its saved index/models, or build and save them."""
    qa_retrieval.load_or_build()
    small_talk.load_or_build()
    intent_matcher.load_or_build()
    booking_store.load()

def new_state():
    """Conversation state shared with the dialogue manager."""
    return {
        "name": None,          # user's name once they tell us
        "booking": None,       # in-progress booking details, None if not booking
        "pending": None,       # follow-up question the bot is waiting on
        "should_exit": False,  # set True by the dialogue manager on a confirmed goodbye
    }

def say(text):
    print(responses_nlg.BOT_PREFIX + text)

# Chatbot I/O loop
#  Handling exceptions: https://docs.python.org/3/tutorial/errors.html#handling-exceptions
#  KeyboardInterrupt:   https://docs.python.org/3/library/exceptions.html#KeyboardInterrupt
#  EOFError from input(): https://docs.python.org/3/library/functions.html#input
def main():
    load_resources()
    state = new_state()
    say(responses_nlg.WELCOME)
    while not state["should_exit"]:
        try:
            user_input = input(responses_nlg.USER_PROMPT).strip()
        except (KeyboardInterrupt, EOFError):
            print()
            say(responses_nlg.goodbye(state["name"]))
            break
        
        if not user_input:
            say(responses_nlg.pick(responses_nlg.EMPTY_INPUT))
            continue

        say(dialogue_manager.handle(user_input, state))

if __name__ == "__main__":
    main()