#scores the usability test
#  Ulster University, Chatbot Usability Questionnaire (CUQ): https://www.ulster.ac.uk/research/topic/computer-science/artificial-intelligence/projects/cuq

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "results"

STATEMENTS = [
    "Personality was realistic and engaging", "Seemed too robotic",
    "Was welcoming during initial setup", "Seemed very unfriendly",
    "Explained its scope and purpose well", "Gave no indication as to its purpose",
    "Was easy to navigate", "Would be easy to get confused",
    "Understood me well", "Failed to recognise a lot of my inputs",
    "Responses were useful and informative", "Responses were irrelevant",
    "Coped well with errors or mistakes", "Seemed unable to handle any errors",
    "Was very easy to use", "Was very complex",
]
QUESTIONS = [f"q{i}" for i in range(1, 17)]
NEGATIVE = QUESTIONS[1::2]   # even-numbered statements are negative
LEVELS = ["Strongly disagree", "Disagree", "Neutral", "Agree", "Strongly agree"]

# Read the questionnaire answers, skipping blank rows.
def read_responses():
    df = pd.read_csv(HERE / "cuq_responses.csv")
    return df.dropna(subset=["participant"])

# CUQ score out of 100 per participant
def cuq_scores(df):
    coded = df[QUESTIONS].copy()
    coded[NEGATIVE] = 6 - coded[NEGATIVE]
    return (coded.sum(axis=1) - 16) / 64 * 100

# Figure 4: stacked bar chart of the raw answers, one bar per statement (Lab 4 3.3.2).
def chart(df):
    data = {level: [(df[q] == v).sum() for q in QUESTIONS] for v, level in enumerate(LEVELS, start=1)}
    labels = [f"{'(+)' if i % 2 == 0 else '(-)'} {i + 1}. {s}" for i, s in enumerate(STATEMENTS)]
    counts = pd.DataFrame(data, index=labels)

    ax = counts.plot(kind="barh", stacked=True, figsize=(10, 7), colormap="viridis")

    ax.invert_yaxis()
    plt.xlabel("Number of responses")
    plt.ylabel("Statement")
    plt.title(f"Chatbot Usability Questionnaire responses ({len(df)} participants)\n"
              "(+) positive statement: agreeing is good   (-) negative statement: disagreeing is good")
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5)

    plt.savefig(OUT / "fig_cuq_responses.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("Saved fig_cuq_responses.png")


def main():
    OUT.mkdir(exist_ok=True)
    df = read_responses()
    if df.empty:
        print("No responses yet - fill in cuq_responses.csv first.")
        return

    # CUQ scores.
    scores = cuq_scores(df)
    print(f"Chatbot Usability Questionnaire ({len(df)} participants)")
    for p, s in zip(df["participant"], scores):
        print(f"  {p}: {s:.1f}")
    print(f"Mean CUQ score: {scores.mean():.1f} out of 100 (standard deviation {scores.std(ddof=0):.1f})")
    print(f"Lowest {scores.min():.1f}, highest {scores.max():.1f}")

    # Mean raw answer per statement, 1 = strongly disagree, 5 = strongly agree.
    print("\nMean answer per statement (raw, not reverse-coded):")
    for i, q in enumerate(QUESTIONS):
        sign = "(+)" if i % 2 == 0 else "(-)"
        print(f"  {sign} {i + 1}. {STATEMENTS[i]}: {df[q].mean():.1f}")

    chart(df)


if __name__ == "__main__":
    main()
