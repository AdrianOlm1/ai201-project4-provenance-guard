"""Scoring layer — blend signals into one calibrated verdict.

Takes the three signals, blends whichever are available into a single
`ai_probability`, then maps it to an attribution category with **asymmetric,
human-protective thresholds** (a false 'AI' accusation is the costly error) and
reports a confidence that drives the transparency label.
"""

from .llm_signal import llm_signal
from .stylometric_signal import stylometric_signal
from .lexical_signal import lexical_signal

# Blend weights (sum to 1.0 when all signals present). LLM is the most informative
# single signal; the heuristics are noisier individually but cheap and deterministic.
WEIGHTS = {"llm": 0.55, "stylometric": 0.25, "lexical": 0.20}

# Asymmetric thresholds — see planning.md §2. High bar to flag AI, generous bar for
# human, wide uncertain band skewed toward the AI side.
AI_THRESHOLD = 0.75      # ai_probability >= this -> likely_ai
HUMAN_THRESHOLD = 0.40   # ai_probability <= this -> likely_human


def _blend(signal_pairs):
    """Weighted average over available (weight, p_ai) pairs, renormalizing weights."""
    avail = [(w, p) for w, p in signal_pairs if p is not None]
    total_w = sum(w for w, _ in avail)
    if total_w == 0:
        return 0.5
    return sum(w * p for w, p in avail) / total_w


def score(signals):
    """Combine raw signal dicts into a verdict.

    `signals` = {"llm": {...}, "stylometric": {...}, "lexical": {...}}.
    Returns ai_probability, attribution, confidence, the per-signal scores, and the
    weights actually applied (after renormalization for any missing signal).
    """
    llm_p = signals["llm"].get("p_ai")
    sty_p = signals["stylometric"]["p_ai"]
    lex_p = signals["lexical"]["p_ai"]

    ai_probability = _blend([
        (WEIGHTS["llm"], llm_p),
        (WEIGHTS["stylometric"], sty_p),
        (WEIGHTS["lexical"], lex_p),
    ])
    ai_probability = round(ai_probability, 4)

    if ai_probability >= AI_THRESHOLD:
        attribution = "likely_ai"
    elif ai_probability <= HUMAN_THRESHOLD:
        attribution = "likely_human"
    else:
        attribution = "uncertain"

    # Confidence = mass behind the leaning direction; always in [0.5, 1.0].
    confidence = round(max(ai_probability, 1.0 - ai_probability), 4)

    llm_available = signals["llm"].get("available", False)
    applied = dict(WEIGHTS)
    if not llm_available:
        # Renormalize the two heuristics so weights still sum to 1 for transparency.
        denom = WEIGHTS["stylometric"] + WEIGHTS["lexical"]
        applied = {
            "llm": 0.0,
            "stylometric": round(WEIGHTS["stylometric"] / denom, 4),
            "lexical": round(WEIGHTS["lexical"] / denom, 4),
        }

    return {
        "ai_probability": ai_probability,
        "attribution": attribution,
        "confidence": confidence,
        "signal_scores": {
            "llm": llm_p,
            "stylometric": sty_p,
            "lexical": lex_p,
        },
        "weights_applied": applied,
        "llm_available": llm_available,
        "reliability": "full" if llm_available else "reduced (heuristics only)",
    }


def run_pipeline(text):
    """Run all three signals on `text` and return the raw signals + the scored verdict.

    This is the single entry point the Flask app calls.
    """
    signals = {
        "llm": llm_signal(text),
        "stylometric": stylometric_signal(text),
        "lexical": lexical_signal(text),
    }
    verdict = score(signals)
    return signals, verdict
