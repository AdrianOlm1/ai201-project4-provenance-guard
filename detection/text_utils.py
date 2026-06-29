"""Small shared text helpers for the heuristic signals (pure Python, no deps)."""

import re

_SENTENCE_SPLIT = re.compile(r"[.!?]+(?:\s+|$)")
_WORD = re.compile(r"[A-Za-z']+")

# A compact English stopword list — enough to estimate function-word density.
STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "while", "of", "to", "in", "on",
    "for", "with", "as", "at", "by", "from", "is", "are", "was", "were", "be",
    "been", "being", "it", "its", "this", "that", "these", "those", "i", "you",
    "he", "she", "we", "they", "them", "his", "her", "their", "our", "my", "your",
    "not", "no", "so", "than", "then", "there", "here", "which", "who", "what",
    "about", "into", "over", "after", "before", "between", "out", "up", "down",
    "can", "will", "would", "should", "could", "may", "might", "do", "does", "did",
    "have", "has", "had", "more", "most", "some", "such", "only", "own", "same",
}

# Casual / conversational markers that lean human.
CASUAL_MARKERS = {
    "honestly", "literally", "kinda", "gonna", "wanna", "yeah", "ok",
    "okay", "lol", "tbh", "anyway", "stuff", "thing", "things", "really", "pretty",
    "like", "just", "actually", "basically", "whatever", "guess",
}


def sentences(text):
    """Split text into non-empty sentence strings."""
    parts = [s.strip() for s in _SENTENCE_SPLIT.split(text)]
    return [s for s in parts if s]


def words(text):
    """Lowercase word tokens (apostrophes kept so contractions survive)."""
    return [w.lower() for w in _WORD.findall(text)]


def stdev(xs):
    """Population standard deviation; 0.0 for <2 elements."""
    n = len(xs)
    if n < 2:
        return 0.0
    mean = sum(xs) / n
    return (sum((x - mean) ** 2 for x in xs) / n) ** 0.5


def clamp01(x):
    """Clamp a value into [0, 1]."""
    return max(0.0, min(1.0, x))


def linmap(x, lo, hi):
    """Linearly map x from [lo, hi] onto [0, 1], clamped. hi may be < lo to invert."""
    if hi == lo:
        return 0.5
    return clamp01((x - lo) / (hi - lo))
