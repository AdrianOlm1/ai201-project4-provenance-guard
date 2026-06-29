"""Signal 2 — Stylometric / structural heuristics.

Reads the *architecture* of the writing: how sentence lengths vary, how long they
are on average, punctuation density, and how often the author uses contractions and
casual markers. Human writing is "bursty" (high variance, contractions, slang);
instruction-tuned AI regresses to a fluent, uniform mean.

Output: a float p_ai in [0, 1] plus the raw features, so the verdict is explainable.
"""

import re

from .text_utils import sentences, words, stdev, clamp01, linmap, CASUAL_MARKERS

_CONTRACTION = re.compile(r"\b\w+'(?:s|re|ve|ll|d|t|m)\b", re.IGNORECASE)
_PUNCT = re.compile(r"[,;:\-—()\"]")


def _features(text):
    sents = sentences(text)
    toks = words(text)
    n_words = max(len(toks), 1)

    sent_lengths = [len(words(s)) for s in sents] or [n_words]
    mean_len = sum(sent_lengths) / len(sent_lengths)
    # Burstiness = coefficient of variation of sentence length (variance, normalized).
    burstiness = stdev(sent_lengths) / mean_len if mean_len else 0.0

    contraction_rate = len(_CONTRACTION.findall(text)) / n_words
    casual_rate = sum(1 for t in toks if t in CASUAL_MARKERS) / n_words
    punct_density = len(_PUNCT.findall(text)) / n_words

    return {
        "n_sentences": len(sents),
        "mean_sentence_length": round(mean_len, 2),
        "burstiness": round(burstiness, 3),
        "contraction_rate": round(contraction_rate, 3),
        "casual_rate": round(casual_rate, 3),
        "punctuation_density": round(punct_density, 3),
    }


def stylometric_signal(text):
    """Return {'p_ai': float, 'features': {...}} for the structural signal.

    Sub-scores each push toward AI (1.0) or human (0.0); we average them. Breakpoints
    are calibrated on the project's reference inputs (see README confidence section).
    """
    f = _features(text)

    # Low burstiness -> AI. cv ~0.25 reads very uniform; ~0.8 reads human-bursty.
    burst_ai = 1.0 - linmap(f["burstiness"], 0.20, 0.75)
    # Very long uniform sentences lean AI; short ones lean human.
    length_ai = linmap(f["mean_sentence_length"], 12, 28)
    # Contractions strongly lean human (any meaningful rate ~ human).
    contraction_ai = 1.0 - linmap(f["contraction_rate"], 0.0, 0.04)
    # Casual markers lean human.
    casual_ai = 1.0 - linmap(f["casual_rate"], 0.0, 0.05)
    # Punctuation: humans use more varied/dense punctuation; very sparse -> AI.
    punct_ai = 1.0 - linmap(f["punctuation_density"], 0.04, 0.14)

    parts = {
        "burstiness": burst_ai,
        "sentence_length": length_ai,
        "contractions": contraction_ai,
        "casual_markers": casual_ai,
        "punctuation": punct_ai,
    }
    # Burstiness + contractions are the most reliable, so weight them a bit higher.
    weights = {
        "burstiness": 0.30,
        "sentence_length": 0.15,
        "contractions": 0.25,
        "casual_markers": 0.15,
        "punctuation": 0.15,
    }
    p_ai = sum(parts[k] * weights[k] for k in parts)

    # Tiny inputs are unreliable -> pull toward the uncertain centre.
    if f["n_sentences"] < 2:
        p_ai = 0.5 + (p_ai - 0.5) * 0.4

    return {
        "p_ai": round(clamp01(p_ai), 4),
        "features": f,
        "subscores": {k: round(v, 3) for k, v in parts.items()},
    }
