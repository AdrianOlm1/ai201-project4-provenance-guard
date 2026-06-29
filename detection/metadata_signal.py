"""Metadata provenance signal — the multi-modal (image) content type.

Text isn't the only thing platforms host. This signal handles a **second content type**:
image-provenance metadata. Instead of reading prose, it inspects the structured metadata
that travels with an image — what software produced it, whether it carries real camera
EXIF, and whether it carries a C2PA "content credential" that explicitly marks it as
AI-generated.

It returns the same `p_ai ∈ [0,1]` shape as the text signals, so it plugs into the same
scoring + label + audit machinery. Inputs (all optional) on the `metadata` dict:

    generator_software   e.g. "Midjourney", "Canon EOS R5", "Adobe Photoshop"
    has_camera_exif      bool — real photos carry camera EXIF
    has_c2pa_ai_marker   bool — C2PA credential flagging AI generation (authoritative)
    description          str  — optional human/AI caption; analyzed by the text signals
"""

# Known generative-image tools (substring match, lowercased).
AI_GENERATORS = {
    "midjourney", "dall-e", "dall·e", "dalle", "stable diffusion", "stablediffusion",
    "firefly", "leonardo", "ideogram", "flux", "imagen", "sora", "runway", "nightcafe",
    "artbreeder", "craiyon", "bing image creator", "copilot", "gemini", "grok",
}

# Camera makers / phone brands that indicate a real capture device.
CAMERA_HINTS = {
    "canon", "nikon", "sony", "fujifilm", "fuji", "olympus", "panasonic", "leica",
    "pentax", "hasselblad", "apple", "iphone", "samsung", "galaxy", "google", "pixel",
    "huawei", "xiaomi", "oneplus", "gopro", "dji",
}


def metadata_signal(metadata):
    """Return {'available': bool, 'p_ai': float, 'features': {...}, 'rationale': str}."""
    sw = (metadata.get("generator_software") or "").strip().lower()
    has_exif = bool(metadata.get("has_camera_exif"))
    c2pa_ai = bool(metadata.get("has_c2pa_ai_marker"))

    features = {
        "generator_software": sw or None,
        "has_camera_exif": has_exif,
        "has_c2pa_ai_marker": c2pa_ai,
    }

    # C2PA content credential is authoritative when present.
    if c2pa_ai:
        return {"available": True, "p_ai": 0.97, "features": features,
                "rationale": "C2PA content credential explicitly marks this as AI-generated."}

    if sw and any(g in sw for g in AI_GENERATORS):
        return {"available": True, "p_ai": 0.92, "features": features,
                "rationale": f"Generator software '{sw}' is a known AI image tool."}

    if sw and any(c in sw for c in CAMERA_HINTS):
        return {"available": True, "p_ai": 0.12, "features": features,
                "rationale": f"Software/device '{sw}' looks like a real capture device."}

    if has_exif and not sw:
        return {"available": True, "p_ai": 0.22, "features": features,
                "rationale": "Camera EXIF present and no AI generator tag."}

    if not has_exif and not sw:
        return {"available": True, "p_ai": 0.60, "features": features,
                "rationale": "No camera EXIF and no software tag — provenance stripped; leans AI."}

    return {"available": True, "p_ai": 0.5, "features": features,
            "rationale": "Insufficient metadata to determine provenance."}
