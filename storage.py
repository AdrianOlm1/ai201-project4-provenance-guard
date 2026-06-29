"""SQLite persistence for Provenance Guard.

Two tables:
  * submissions — one row per classified piece of content (the current status).
  * audit_log   — append-only structured event stream (classifications + appeals +
                  certificates). This is the canonical record graders read via /log.

SQLite is built into Python, so there is nothing to install. The DB file path is
configurable (tests use an isolated file / :memory:).
"""

import json
import sqlite3
from datetime import datetime, timezone

DEFAULT_DB = "provenance_guard.db"


def _now_iso():
    now = datetime.now(timezone.utc)
    return now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"


class Store:
    def __init__(self, db_path=DEFAULT_DB):
        self.db_path = db_path
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self):
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS submissions (
                content_id      TEXT PRIMARY KEY,
                creator_id      TEXT NOT NULL,
                content_type    TEXT NOT NULL DEFAULT 'text',
                text            TEXT NOT NULL,
                created_at      TEXT NOT NULL,
                attribution     TEXT NOT NULL,
                ai_probability  REAL NOT NULL,
                confidence      REAL NOT NULL,
                llm_score       REAL,
                stylometric_score REAL,
                lexical_score   REAL,
                signals_json    TEXT NOT NULL,
                label           TEXT NOT NULL,
                status          TEXT NOT NULL,
                appeal_reasoning TEXT
            );

            CREATE TABLE IF NOT EXISTS audit_log (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                content_id  TEXT NOT NULL,
                creator_id  TEXT,
                event_type  TEXT NOT NULL,
                timestamp   TEXT NOT NULL,
                payload     TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS credentials (
                creator_id  TEXT PRIMARY KEY,
                credential  TEXT NOT NULL,
                issued_at   TEXT NOT NULL
            );
            """
        )
        self._conn.commit()

    # ---- submissions -----------------------------------------------------------

    def save_submission(self, row):
        row = {"content_type": "text", "llm_score": None, "stylometric_score": None,
               "lexical_score": None, **row}
        self._conn.execute(
            """INSERT INTO submissions
               (content_id, creator_id, content_type, text, created_at, attribution,
                ai_probability, confidence, llm_score, stylometric_score, lexical_score,
                signals_json, label, status, appeal_reasoning)
               VALUES (:content_id, :creator_id, :content_type, :text, :created_at,
                       :attribution, :ai_probability, :confidence, :llm_score,
                       :stylometric_score, :lexical_score, :signals_json, :label, :status,
                       :appeal_reasoning)""",
            row,
        )
        self._conn.commit()

    def get_submission(self, content_id):
        cur = self._conn.execute(
            "SELECT * FROM submissions WHERE content_id = ?", (content_id,)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def set_status(self, content_id, status, appeal_reasoning=None):
        self._conn.execute(
            "UPDATE submissions SET status = ?, appeal_reasoning = ? WHERE content_id = ?",
            (status, appeal_reasoning, content_id),
        )
        self._conn.commit()

    def list_submissions(self, status=None, limit=100):
        if status:
            cur = self._conn.execute(
                "SELECT * FROM submissions WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status, limit),
            )
        else:
            cur = self._conn.execute(
                "SELECT * FROM submissions ORDER BY created_at DESC LIMIT ?", (limit,)
            )
        return [dict(r) for r in cur.fetchall()]

    # ---- audit log -------------------------------------------------------------

    def log_event(self, content_id, event_type, payload, creator_id=None):
        self._conn.execute(
            """INSERT INTO audit_log (content_id, creator_id, event_type, timestamp, payload)
               VALUES (?, ?, ?, ?, ?)""",
            (content_id, creator_id, event_type, _now_iso(), json.dumps(payload)),
        )
        self._conn.commit()

    def get_log(self, limit=50, status=None):
        cur = self._conn.execute(
            "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
        )
        entries = []
        for r in cur.fetchall():
            entry = {
                "id": r["id"],
                "content_id": r["content_id"],
                "creator_id": r["creator_id"],
                "event_type": r["event_type"],
                "timestamp": r["timestamp"],
            }
            entry.update(json.loads(r["payload"]))
            entries.append(entry)
        if status:
            entries = [e for e in entries if e.get("status") == status]
        return entries

    # ---- credentials (provenance certificate stretch) --------------------------

    def save_credential(self, creator_id, credential):
        self._conn.execute(
            "INSERT OR REPLACE INTO credentials (creator_id, credential, issued_at) "
            "VALUES (?, ?, ?)",
            (creator_id, credential, _now_iso()),
        )
        self._conn.commit()

    def get_credential(self, creator_id):
        cur = self._conn.execute(
            "SELECT * FROM credentials WHERE creator_id = ?", (creator_id,)
        )
        r = cur.fetchone()
        return dict(r) if r else None

    def is_verified_human(self, creator_id):
        return self.get_credential(creator_id) is not None

    # ---- analytics (dashboard stretch) -----------------------------------------

    def analytics(self):
        c = self._conn
        total = c.execute("SELECT COUNT(*) FROM submissions").fetchone()[0]
        by_attr = {
            r["attribution"]: r["n"]
            for r in c.execute(
                "SELECT attribution, COUNT(*) n FROM submissions GROUP BY attribution"
            ).fetchall()
        }
        under_review = c.execute(
            "SELECT COUNT(*) FROM submissions WHERE status = 'under_review'"
        ).fetchone()[0]
        avg_conf = c.execute("SELECT AVG(confidence) FROM submissions").fetchone()[0]
        appeals = c.execute(
            "SELECT COUNT(*) FROM audit_log WHERE event_type = 'appeal'"
        ).fetchone()[0]
        return {
            "total_submissions": total,
            "by_attribution": by_attr,
            "appeals_filed": appeals,
            "under_review": under_review,
            "appeal_rate": round(appeals / total, 3) if total else 0.0,
            "average_confidence": round(avg_conf, 3) if avg_conf is not None else None,
        }

    def now_iso(self):
        return _now_iso()
