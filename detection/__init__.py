"""Provenance Guard detection pipeline.

Three independent signals, each returning a probability in [0, 1] that a piece of
text is AI-generated:

    1. llm_signal        — semantic   (Groq llama-3.3-70b-versatile)
    2. stylometric_signal — structural (sentence architecture)
    3. lexical_signal    — vocabulary (word-level statistics)

`scoring.score()` blends whichever signals are available into a single calibrated
`ai_probability`, an attribution category, and a reported confidence.
"""

from .llm_signal import llm_signal
from .stylometric_signal import stylometric_signal
from .lexical_signal import lexical_signal
from .metadata_signal import metadata_signal
from .scoring import score, run_pipeline, run_image_pipeline
from .labels import make_label, LABEL_VARIANTS

__all__ = [
    "llm_signal",
    "stylometric_signal",
    "lexical_signal",
    "metadata_signal",
    "score",
    "run_pipeline",
    "run_image_pipeline",
    "make_label",
    "LABEL_VARIANTS",
]
