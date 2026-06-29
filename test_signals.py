"""Calibration harness — run the detection pipeline on the project's reference inputs.

Run:  python test_signals.py

Prints each signal's p_ai separately plus the combined verdict, so you can see which
signal is driving (or misbehaving on) each case. Runs fully offline when GROQ_API_KEY
is unset — the LLM signal degrades and scoring falls back to the two heuristics.
"""

import sys

from dotenv import load_dotenv

from detection import run_pipeline, make_label

# Load GROQ_API_KEY from .env if present, so the LLM signal runs when configured.
load_dotenv()

# Windows consoles default to cp1252, which can't encode the label emoji.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CASES = {
    "clearly AI (formal essay)": (
        "Artificial intelligence represents a transformative paradigm shift in modern "
        "society. It is important to note that while the benefits of AI are numerous, it "
        "is equally essential to consider the ethical implications. Furthermore, "
        "stakeholders across various sectors must collaborate to ensure responsible "
        "deployment."
    ),
    "clearly human (casual review)": (
        "ok so i finally tried that new ramen place downtown and honestly? underwhelming. "
        "the broth was fine but they put WAY too much sodium in it and i was thirsty for "
        "like three hours after. my friend got the spicy version and said it was better. "
        "probably won't go back unless someone drags me there"
    ),
    "borderline: formal human": (
        "The relationship between monetary policy and asset price inflation has been "
        "extensively studied in the literature. Central banks face a fundamental tension "
        "between their mandate for price stability and the unintended consequences of "
        "prolonged low interest rates on equity and real estate valuations."
    ),
    "borderline: lightly-edited AI": (
        "I've been thinking a lot about remote work lately. There are genuine tradeoffs — "
        "flexibility and no commute on one side, isolation and blurred work-life "
        "boundaries on the other. Studies show productivity varies widely by individual "
        "and role type."
    ),
}


def main():
    for name, text in CASES.items():
        signals, verdict = run_pipeline(text)
        label = make_label(verdict["attribution"], verdict["confidence"])
        print("=" * 78)
        print(name)
        print("-" * 78)
        llm = signals["llm"]
        print(f"  signal 1 (LLM)         p_ai = {llm.get('p_ai')}  "
              f"(available={llm.get('available')})")
        print(f"  signal 2 (stylometric) p_ai = {signals['stylometric']['p_ai']}  "
              f"{signals['stylometric']['features']}")
        print(f"  signal 3 (lexical)     p_ai = {signals['lexical']['p_ai']}  "
              f"{signals['lexical']['features']}")
        print(f"  -> ai_probability = {verdict['ai_probability']}  "
              f"attribution = {verdict['attribution']}  "
              f"confidence = {verdict['confidence']}")
        print(f"  -> reliability = {verdict['reliability']}")
        print("  label:")
        for line in label.splitlines():
            print(f"      {line}")
        print()


if __name__ == "__main__":
    main()
