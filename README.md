# LEA Chatbot – London Estate Agency Booking Assistant

A command-line chatbot for a London estate agency. It can:

- book, view, change or cancel a property viewing
- answer questions about the estate agency (opening hours, fees and so on)
- answer general questions
- make small talk and remember your name

## Report and demo video

- 📄 **Report:** [Estate Agency Chatbot Report.pdf](Estate%20Agency%20Chatbot%20Report.pdf)
- 🎬 **Demo video:** [Demonstration Video.mp4](Demonstration%20Video.mp4)

## How to run

You need Python 3.10 or newer (built and tested on Python 3.11).

1. Install the packages:

   ```bash
   pip install nltk scikit-learn numpy pandas scipy matplotlib seaborn
   ```

2. Go into the code folder and start the chatbot:

   ```bash
   cd "LEA Chabot/LEA Chabot Code"
   python main.py
   ```

The NLTK data the bot needs is downloaded automatically the first time it runs. The trained models are already saved in `models/`. If you delete them, they are rebuilt from the CSV files in `data/` on the next run.

## Things to try

```text
viewing for 2 on Friday at 7pm
show my viewings
change my viewing
cancel my viewing
when are you open?
do you charge tenant fees?
my name is Max
how are you?
help
bye
```

## Running the evaluation

From inside `LEA Chabot/LEA Chabot Code`:

```bash
python evaluation/evaluate.py                    # intent, Q&A and threshold tests
python evaluation/usability/analyse_usability.py # usability questionnaire (CUQ) scores
```

Results and figures are saved to `evaluation/results/`.

## Project layout

```text
LEA Chabot/LEA Chabot Code/
├── main.py               # entry point, runs the chat loop
├── dialogue_manager.py   # decides what to do with each message
├── intent_matcher.py     # classifies what the user wants
├── qa_retrieval.py       # answers questions from the Q&A data
├── small_talk.py         # small talk replies
├── transaction.py        # booking, changing and cancelling viewings
├── slot_parser.py        # pulls dates, times and group size out of messages
├── booking_store.py      # saves bookings to data/bookings.json
├── identity.py           # remembers the user's name
├── responses_nlg.py      # the bot's reply text
├── preprocessing.py      # tokenising, stemming, lemmatising
├── data/                 # intents, Q&A, FAQ, small talk, availability, bookings
├── models/               # saved trained models
└── evaluation/           # test sets, evaluation scripts and results
```
