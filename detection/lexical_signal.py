"""Signal 3 — Lexical / vocabulary heuristics  (ENSEMBLE stretch).

Reads *word choice* rather than sentence shape: vocabulary diversity (type-token
ratio), proportion of words used exactly once (hapax legomena), how often the same
two-word sequence repeats, and function-word (stopword) density. Human writing tends
to reach for rarer words and repeat itself less mechanically; AI text clusters around
common vocabulary with telltale repeated connective phrases.

This is a genuinely different level from signal 2 (which never looks at *which* words
are used, only how sentences are built), which is why it earns a place in the ensemble.

Output: a float p_ai in [0, 1] plus raw features.
"""

from .text_utils import words, clamp01, linmap, STOPWORDS

# "Slop phrases" — connective / hedging boilerplate that instruction-tuned models
# over-produce. Their PRESENCE is evidence toward AI; absence says little (so this only
# pushes upward, keeping the signal human-protective). Generalizes across AI text, not
# tuned to any one sample.
AI_PHRASES = [
    "it is important to note", "it is worth noting", "it is essential", "furthermore",
    "moreover", "in conclusion", "delve into", "paradigm shift", "navigate the",
    "testament to", "plays a crucial role", "plays a vital role", "stakeholders",
    "leverage", "underscore", "multifaceted", "in today's", "tapestry", "robust",
    "in the realm of", "a wide range of", "ensure responsible", "transformative",
    "it is equally", "across various",
]


def _ai_phrase_hits(text):
    low = text.lower()
    return sum(low.count(p) for p in AI_PHRASES)


def _features(text):
    toks = words(text)
    n = max(len(toks), 1)
    types = set(toks)

    ttr = len(types) / n  # type-token ratio (vocabulary diversity)

    counts = {}
    for t in toks:
        counts[t] = counts.get(t, 0) + 1
    hapax = sum(1 for w, c in counts.items() if c == 1) / n  # words used once

    bigrams = list(zip(toks, toks[1:]))
    bg_counts = {}
    for bg in bigrams:
        bg_counts[bg] = bg_counts.get(bg, 0) + 1
    repeated_bigrams = (
        sum(c for c in bg_counts.values() if c > 1) / len(bigrams)
        if bigrams else 0.0
    )

    stopword_density = sum(1 for t in toks if t in STOPWORDS) / n

    # AI slop-phrase rate per 100 words (presence is evidence toward AI).
    ai_phrase_rate = _ai_phrase_hits(text) / n * 100

    return {
        "n_words": len(toks),
        "type_token_ratio": round(ttr, 3),
        "hapax_ratio": round(hapax, 3),
        "repeated_bigram_ratio": round(repeated_bigrams, 3),
        "stopword_density": round(stopword_density, 3),
        "ai_phrase_rate_per_100w": round(ai_phrase_rate, 2),
    }


def lexical_signal(text):
    """Return {'p_ai': float, 'features': {...}} for the lexical signal."""
    f = _features(text)

    # Low diversity / low hapax -> AI (vocabulary clusters around common words).
    ttr_ai = 1.0 - linmap(f["type_token_ratio"], 0.45, 0.75)
    hapax_ai = 1.0 - linmap(f["hapax_ratio"], 0.35, 0.65)
    # High repeated-bigram ratio -> AI (mechanical phrase reuse).
    repeat_ai = linmap(f["repeated_bigram_ratio"], 0.0, 0.10)
    # Stopword density: both extremes are odd; AI tends to sit high-ish and uniform.
    stop_ai = linmap(f["stopword_density"], 0.40, 0.58)
    # Slop phrases: 0 -> neutral-ish, ~3 per 100 words -> strong AI tell.
    phrase_ai = linmap(f["ai_phrase_rate_per_100w"], 0.0, 3.0)

    parts = {
        "diversity": ttr_ai,
        "hapax": hapax_ai,
        "repetition": repeat_ai,
        "stopwords": stop_ai,
        "slop_phrases": phrase_ai,
    }
    weights = {
        "diversity": 0.24, "hapax": 0.24, "repetition": 0.20,
        "stopwords": 0.12, "slop_phrases": 0.20,
    }
    p_ai = sum(parts[k] * weights[k] for k in parts)

    # Short texts: ratios are unstable, pull toward centre.
    if f["n_words"] < 40:
        p_ai = 0.5 + (p_ai - 0.5) * 0.5

    return {
        "p_ai": round(clamp01(p_ai), 4),
        "features": f,
        "subscores": {k: round(v, 3) for k, v in parts.items()},
    }
