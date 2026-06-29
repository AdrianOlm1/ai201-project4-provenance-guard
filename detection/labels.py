"""Transparency label layer — render the reader-facing label.

Three variants, keyed by the attribution category, each written in plain language with
the confidence made legible to a non-technical reader and (for the AI variant) an
appeal pointer because the verdict can be wrong. The exact strings here are the
canonical source for the three label variants documented in the README.
"""

# Templates use {pct} for the integer confidence percentage.
LABEL_VARIANTS = {
    "likely_ai": (
        "🤖 Likely AI-generated  ·  {pct}% confidence\n"
        "Our analysis suggests this text was probably produced with significant help "
        "from an AI writing tool. This is an automated estimate, not a certainty — "
        "detection can be wrong. If you wrote this yourself, you can appeal this label."
    ),
    "likely_human": (
        "✍️ Likely human-written  ·  {pct}% confidence\n"
        "Our analysis found the patterns we'd expect from human writing. This is an "
        "automated estimate, not a guarantee of authorship."
    ),
    "uncertain": (
        "❔ Origin uncertain  ·  not enough signal to call it\n"
        "Our analysis couldn't confidently tell whether this was written by a person "
        "or an AI. We're showing this honestly rather than guessing. Treat the "
        "authorship as unverified."
    ),
}


def make_label(attribution, confidence, verified_human=False):
    """Return the reader-facing label text for an attribution + confidence.

    `confidence` is a 0-1 float; we surface it as an integer percentage. The uncertain
    variant intentionally omits a number — a precise percentage on a coin-flip implies
    false precision. A `verified_human` creator gets a badge prepended.
    """
    pct = int(round(confidence * 100))
    text = LABEL_VARIANTS[attribution].format(pct=pct)
    if verified_human:
        text = "✔ Verified human (credentialed creator)\n" + text
    return text
