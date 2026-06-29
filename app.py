"""Provenance Guard — Flask backend.

A pluggable attribution service for creative platforms. Endpoints:

  POST /submit         classify a piece of text -> verdict + transparency label
  POST /appeal         contest a classification -> status "under_review" + audit entry
  GET  /log            recent structured audit-log entries (classifications + appeals)
  GET  /appeals        the human-review queue (submissions currently under_review)
  GET  /content/<id>   fetch one submission's current state
  POST /verify-human   (stretch) issue a "verified human" credential to a creator
  GET  /dashboard      (stretch) analytics: detection mix, appeal rate, avg confidence
  GET  /health         liveness + whether the Groq signal is configured

Detection logic lives in detection/; persistence in storage.py. Run: python app.py
"""

import hashlib
import hmac
import os
import uuid

from dotenv import load_dotenv
from flask import Flask, jsonify, request
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address

from detection import run_pipeline, make_label
from storage import Store

load_dotenv()

app = Flask(__name__)
store = Store(os.environ.get("PROVENANCE_DB", "provenance_guard.db"))

# Secret used to sign "verified human" credentials (stretch feature).
CREDENTIAL_SECRET = os.environ.get("CREDENTIAL_SECRET", "dev-secret-change-me").encode()

# --- Rate limiting ----------------------------------------------------------------
# See README for the reasoning behind these specific numbers. Keyed by client IP.
limiter = Limiter(
    get_remote_address,
    app=app,
    default_limits=[],
    storage_uri="memory://",
)
SUBMIT_LIMITS = "10 per minute;100 per day"


# --- Helpers ----------------------------------------------------------------------

def _bad_request(msg, code=400):
    return jsonify({"error": msg}), code


# --- Endpoints --------------------------------------------------------------------

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "groq_configured": bool(os.environ.get("GROQ_API_KEY")),
        "service": "provenance-guard",
    })


@app.route("/submit", methods=["POST"])
@limiter.limit(SUBMIT_LIMITS)
def submit():
    data = request.get_json(silent=True) or {}
    text = (data.get("text") or "").strip()
    creator_id = (data.get("creator_id") or "").strip()

    if not text:
        return _bad_request("Missing required field: 'text'.")
    if not creator_id:
        return _bad_request("Missing required field: 'creator_id'.")

    # Run the multi-signal pipeline and score it.
    signals, verdict = run_pipeline(text)

    verified = store.is_verified_human(creator_id)
    label = make_label(verdict["attribution"], verdict["confidence"],
                       verified_human=verified)

    content_id = str(uuid.uuid4())
    created_at = store.now_iso()

    store.save_submission({
        "content_id": content_id,
        "creator_id": creator_id,
        "text": text,
        "created_at": created_at,
        "attribution": verdict["attribution"],
        "ai_probability": verdict["ai_probability"],
        "confidence": verdict["confidence"],
        "llm_score": verdict["signal_scores"]["llm"],
        "stylometric_score": verdict["signal_scores"]["stylometric"],
        "lexical_score": verdict["signal_scores"]["lexical"],
        "label": label,
        "status": "classified",
        "appeal_reasoning": None,
    })

    # Structured audit-log entry for the classification decision.
    store.log_event(
        content_id, "classification",
        {
            "creator_id": creator_id,
            "attribution": verdict["attribution"],
            "ai_probability": verdict["ai_probability"],
            "confidence": verdict["confidence"],
            "signal_scores": verdict["signal_scores"],
            "weights_applied": verdict["weights_applied"],
            "reliability": verdict["reliability"],
            "status": "classified",
        },
        creator_id=creator_id,
    )

    return jsonify({
        "content_id": content_id,
        "creator_id": creator_id,
        "attribution": verdict["attribution"],
        "ai_probability": verdict["ai_probability"],
        "confidence": verdict["confidence"],
        "label": label,
        "signals": {
            "llm": {
                "p_ai": signals["llm"].get("p_ai"),
                "available": signals["llm"].get("available", False),
                "rationale": signals["llm"].get("rationale"),
            },
            "stylometric": signals["stylometric"],
            "lexical": signals["lexical"],
        },
        "weights_applied": verdict["weights_applied"],
        "reliability": verdict["reliability"],
        "verified_human": verified,
        "status": "classified",
    })


@app.route("/appeal", methods=["POST"])
def appeal():
    data = request.get_json(silent=True) or {}
    content_id = (data.get("content_id") or "").strip()
    reasoning = (data.get("creator_reasoning") or "").strip()

    if not content_id:
        return _bad_request("Missing required field: 'content_id'.")
    if not reasoning:
        return _bad_request("Missing required field: 'creator_reasoning'.")

    submission = store.get_submission(content_id)
    if not submission:
        return _bad_request(f"No submission found with content_id '{content_id}'.", 404)

    store.set_status(content_id, "under_review", appeal_reasoning=reasoning)

    # Log the appeal beside a snapshot of the original decision.
    store.log_event(
        content_id, "appeal",
        {
            "creator_id": submission["creator_id"],
            "appeal_reasoning": reasoning,
            "status": "under_review",
            "original_decision": {
                "attribution": submission["attribution"],
                "ai_probability": submission["ai_probability"],
                "confidence": submission["confidence"],
                "llm_score": submission["llm_score"],
                "stylometric_score": submission["stylometric_score"],
                "lexical_score": submission["lexical_score"],
            },
        },
        creator_id=submission["creator_id"],
    )

    return jsonify({
        "content_id": content_id,
        "status": "under_review",
        "message": "Appeal received. This content has been flagged for human review.",
        "appeal_reasoning": reasoning,
    })


@app.route("/log", methods=["GET"])
def get_log():
    limit = request.args.get("limit", default=50, type=int)
    status = request.args.get("status", default=None, type=str)
    return jsonify({"entries": store.get_log(limit=limit, status=status)})


@app.route("/appeals", methods=["GET"])
def appeals_queue():
    """Human-review queue: submissions currently under review."""
    rows = store.list_submissions(status="under_review")
    queue = [{
        "content_id": r["content_id"],
        "creator_id": r["creator_id"],
        "text": r["text"],
        "original_attribution": r["attribution"],
        "ai_probability": r["ai_probability"],
        "confidence": r["confidence"],
        "signal_scores": {
            "llm": r["llm_score"],
            "stylometric": r["stylometric_score"],
            "lexical": r["lexical_score"],
        },
        "appeal_reasoning": r["appeal_reasoning"],
        "submitted_at": r["created_at"],
    } for r in rows]
    return jsonify({"under_review": queue, "count": len(queue)})


@app.route("/content/<content_id>", methods=["GET"])
def get_content(content_id):
    r = store.get_submission(content_id)
    if not r:
        return _bad_request(f"No submission found with content_id '{content_id}'.", 404)
    return jsonify(r)


# --- Stretch: provenance certificate ----------------------------------------------

# A trivially simple verification challenge. In a real system this would be a robust
# identity / liveness step; here it demonstrates the credential issuance + display.
_CHALLENGE_ANSWER = "i-am-a-human-creator"


@app.route("/verify-human", methods=["POST"])
def verify_human():
    data = request.get_json(silent=True) or {}
    creator_id = (data.get("creator_id") or "").strip()
    challenge_response = (data.get("challenge_response") or "").strip().lower()

    if not creator_id:
        return _bad_request("Missing required field: 'creator_id'.")
    if challenge_response != _CHALLENGE_ANSWER:
        return _bad_request(
            "Verification failed. Expected challenge_response = "
            f"'{_CHALLENGE_ANSWER}'.", 403)

    credential = hmac.new(
        CREDENTIAL_SECRET, creator_id.encode(), hashlib.sha256
    ).hexdigest()
    store.save_credential(creator_id, credential)
    store.log_event(
        creator_id, "credential_issued",
        {"creator_id": creator_id, "credential_fingerprint": credential[:16]},
        creator_id=creator_id,
    )
    return jsonify({
        "creator_id": creator_id,
        "verified_human": True,
        "credential": credential,
        "note": "Future submissions by this creator display a 'Verified human' badge.",
    })


# --- Stretch: analytics dashboard -------------------------------------------------

@app.route("/dashboard", methods=["GET"])
def dashboard():
    stats = store.analytics()
    if request.args.get("format") == "html":
        rows = "".join(
            f"<tr><td>{k}</td><td>{v}</td></tr>"
            for k, v in stats["by_attribution"].items()
        )
        html = f"""<!doctype html><meta charset="utf-8">
<title>Provenance Guard — Dashboard</title>
<style>body{{font-family:system-ui;margin:2rem;max-width:640px}}
table{{border-collapse:collapse;margin:1rem 0}}td,th{{border:1px solid #ccc;padding:.4rem .8rem}}
.big{{font-size:2rem;font-weight:700}}</style>
<h1>Provenance Guard — Dashboard</h1>
<p class="big">{stats['total_submissions']} submissions</p>
<h2>Detection mix</h2><table><tr><th>Attribution</th><th>Count</th></tr>{rows}</table>
<h2>Appeals</h2>
<p>Appeals filed: <b>{stats['appeals_filed']}</b> &nbsp;·&nbsp;
Appeal rate: <b>{stats['appeal_rate']}</b> &nbsp;·&nbsp;
Under review: <b>{stats['under_review']}</b></p>
<h2>Average confidence</h2><p class="big">{stats['average_confidence']}</p>"""
        return html, 200, {"Content-Type": "text/html; charset=utf-8"}
    return jsonify(stats)


@app.errorhandler(429)
def ratelimit_handler(e):
    return jsonify({
        "error": "rate limit exceeded",
        "detail": str(e.description),
        "limit": SUBMIT_LIMITS,
    }), 429


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
