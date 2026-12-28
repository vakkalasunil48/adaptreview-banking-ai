"""Cloud PostgreSQL persistence layer using pure-Python pg8000 (no libpq/C build needed)."""

from __future__ import annotations

import csv
import io
import json
import os
import ssl
import threading
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import parse_qs, unquote, urlparse

import pg8000.dbapi

from .config import BASE_DIR

_DB_LOCK = threading.RLock()
_CONN: Any = None


def _load_dotenv() -> None:
    """Load key=value pairs from .env in project root if not already set in os.environ."""
    env_path = Path(BASE_DIR) / ".env"
    if not env_path.exists():
        return
    try:
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = val
    except OSError:
        pass


def get_database_url() -> str:
    """Resolve PostgreSQL connection URL from environment or .env file."""
    _load_dotenv()
    url = os.environ.get("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError(
            "DATABASE_URL is not set. Create a free PostgreSQL database on Neon or Render, "
            "then add DATABASE_URL=postgresql://... to C:\\Projects\\AdaptReview\\.env "
            "or set $env:DATABASE_URL in PowerShell."
        )
    if url.startswith("postgres://"):
        url = "postgresql://" + url[len("postgres://") :]
    return url


def _open_pg_connection() -> Any:
    url = get_database_url()
    parsed = urlparse(url)
    query_params = parse_qs(parsed.query)
    sslmode = (query_params.get("sslmode", [""])[0] or "").strip().lower()
    host = parsed.hostname or "localhost"
    port = int(parsed.port or 5432)
    database = parsed.path.lstrip("/")
    user = unquote(parsed.username or "")
    password = unquote(parsed.password or "")

    if sslmode == "disable" or (not sslmode and host in {"localhost", "127.0.0.1"}):
        ssl_ctx = None
    elif sslmode in {"verify-ca", "verify-full"}:
        ssl_ctx = ssl.create_default_context()
    else:
        # Cloud Postgres (Neon / Render External / Supabase): encrypt over TLS
        ssl_ctx = ssl.create_default_context()
        if sslmode == "require":
            ssl_ctx.check_hostname = False
            ssl_ctx.verify_mode = ssl.CERT_NONE

    return pg8000.dbapi.connect(
        user=user,
        password=password,
        host=host,
        port=port,
        database=database,
        ssl_context=ssl_ctx,
        timeout=15,
    )


def _get_connection() -> Any:
    global _CONN
    if _CONN is not None:
        try:
            cur = _CONN.cursor()
            cur.execute("SELECT 1")
            cur.close()
            return _CONN
        except Exception:
            try:
                _CONN.close()
            except Exception:
                pass
            _CONN = None

    _CONN = _open_pg_connection()
    return _CONN


@contextmanager
def _connect() -> Iterator[Any]:
    with _DB_LOCK:
        conn = _get_connection()
        try:
            yield conn
            conn.commit()
        except Exception:
            try:
                conn.rollback()
            except Exception:
                pass
            raise


def _fetchall_dicts(cur: Any) -> list[dict[str, Any]]:
    cols = [desc[0] for desc in (cur.description or [])]
    return [dict(zip(cols, row)) for row in cur.fetchall()]


def _fetchone_dict(cur: Any) -> dict[str, Any] | None:
    row = cur.fetchone()
    if row is None:
        return None
    cols = [desc[0] for desc in (cur.description or [])]
    return dict(zip(cols, row))


def init_db() -> None:
    """Create all PostgreSQL tables required by AdaptReview."""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id SERIAL PRIMARY KEY,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                query TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                confidence DOUBLE PRECISION NOT NULL,
                uncertainty DOUBLE PRECISION NOT NULL,
                historical_rate DOUBLE PRECISION NOT NULL,
                review_score DOUBLE PRECISION NOT NULL,
                decision TEXT NOT NULL,
                status TEXT NOT NULL,
                is_correct BOOLEAN,
                corrected_intent TEXT,
                reviewer_note TEXT,
                latency_ms DOUBLE PRECISION,
                pii_masked BOOLEAN NOT NULL DEFAULT FALSE,
                pii_types TEXT NOT NULL DEFAULT '',
                reviewed_by TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS audit_events (
                id SERIAL PRIMARY KEY,
                created_at TEXT NOT NULL,
                event_type TEXT NOT NULL,
                details_json TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id SERIAL PRIMARY KEY,
                username TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL,
                is_active BOOLEAN NOT NULL DEFAULT TRUE,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS feedback_history (
                intent_name TEXT PRIMARY KEY,
                total_reviewed INTEGER NOT NULL DEFAULT 0,
                total_wrong INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS corrections_log (
                id SERIAL PRIMARY KEY,
                timestamp TEXT NOT NULL,
                query TEXT NOT NULL,
                predicted_intent TEXT NOT NULL,
                is_correct BOOLEAN NOT NULL,
                corrected_intent TEXT,
                source TEXT,
                reviewed_by TEXT,
                confidence DOUBLE PRECISION,
                uncertainty DOUBLE PRECISION,
                historical_rate_before DOUBLE PRECISION,
                review_score DOUBLE PRECISION,
                decision TEXT
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS app_kv (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.close()


# ---------- Staff Users ----------

def seed_default_users(accounts: list[tuple[str, str, str]]) -> None:
    """Seed pilot staff accounts if users table is empty."""
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT COUNT(*) FROM users")
        row = cur.fetchone()
        if row is not None and int(row[0]) > 0:
            cur.close()
            return
        for username, pw_hash, role in accounts:
            cur.execute(
                """
                INSERT INTO users (username, password_hash, role, is_active, created_at)
                VALUES (%s, %s, %s, TRUE, %s)
                ON CONFLICT (username) DO NOTHING
                """,
                (username.strip().lower(), pw_hash, role.strip().lower(), now),
            )
        cur.close()


def upsert_user(username: str, pw_hash: str, role: str) -> None:
    """Create or update a staff account password hash in PostgreSQL."""
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO users (username, password_hash, role, is_active, created_at)
            VALUES (%s, %s, %s, TRUE, %s)
            ON CONFLICT (username) DO UPDATE SET
                password_hash = EXCLUDED.password_hash,
                role = EXCLUDED.role,
                is_active = TRUE
            """,
            (username.strip().lower(), pw_hash, role.strip().lower(), now),
        )
        cur.close()


def get_user_by_username(username: str) -> dict[str, Any] | None:
    """Fetch staff user record by username."""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM users WHERE username = %s", (username.strip().lower(),))
        user = _fetchone_dict(cur)
        cur.close()
        return user


# ---------- Tickets ----------

def create_ticket(
    query: str,
    predicted_intent: str,
    confidence: float,
    uncertainty: float,
    historical_rate: float,
    review_score: float,
    decision: str,
    latency_ms: float,
    pii_masked: bool = False,
    pii_types: list[str] | None = None,
) -> int:
    """Insert a classified banking query ticket into PostgreSQL and return its ID."""
    now = datetime.now(timezone.utc).isoformat()
    status = "PENDING_REVIEW" if decision == "HUMAN REVIEW" else "AUTO_ACCEPTED"
    pii_str = ", ".join(pii_types or [])
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO tickets (
                created_at, updated_at, query, predicted_intent,
                confidence, uncertainty, historical_rate, review_score,
                decision, status, latency_ms, pii_masked, pii_types
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                now,
                now,
                query,
                predicted_intent,
                float(confidence),
                float(uncertainty),
                float(historical_rate),
                float(review_score),
                decision,
                status,
                float(latency_ms),
                bool(pii_masked),
                pii_str,
            ),
        )
        row = cur.fetchone()
        cur.close()
        return int(row[0]) if row else 0


def get_ticket(ticket_id: int) -> dict[str, Any] | None:
    """Fetch a single ticket by ID."""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM tickets WHERE id = %s", (int(ticket_id),))
        row = _fetchone_dict(cur)
        cur.close()
        return row


def resolve_ticket(
    ticket_id: int | None,
    query: str,
    predicted_intent: str,
    is_correct: bool,
    corrected_intent: str | None = None,
    reviewer_note: str = "",
    reviewed_by: str = "staff",
) -> int | None:
    """Mark a matching ticket as RESOLVED in PostgreSQL."""
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        target_id = ticket_id
        if target_id is None:
            cur.execute(
                """
                SELECT id FROM tickets
                WHERE query = %s AND predicted_intent = %s
                ORDER BY id DESC LIMIT 1
                """,
                (query, predicted_intent),
            )
            row = cur.fetchone()
            if row is not None:
                target_id = int(row[0])

        if target_id is None:
            cur.close()
            return None

        cur.execute(
            """
            UPDATE tickets
            SET updated_at = %s,
                status = 'RESOLVED',
                is_correct = %s,
                corrected_intent = %s,
                reviewer_note = %s,
                reviewed_by = %s
            WHERE id = %s
            """,
            (
                now,
                bool(is_correct),
                corrected_intent,
                reviewer_note.strip(),
                reviewed_by.strip(),
                int(target_id),
            ),
        )
        cur.close()
        return int(target_id)


def list_tickets(
    status: str | None = None,
    decision: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    """List tickets with optional filters plus queue summary counts."""
    safe_limit = max(1, min(int(limit), 500))
    clauses: list[str] = []
    params: list[Any] = []
    if status:
        clauses.append("status = %s")
        params.append(status.strip().upper())
    if decision:
        clauses.append("decision = %s")
        params.append(decision.strip().upper())

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""

    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            f"SELECT * FROM tickets {where_sql} ORDER BY id DESC LIMIT %s",
            (*params, safe_limit),
        )
        tickets = _fetchall_dicts(cur)

        cur.execute("SELECT status, COUNT(*) FROM tickets GROUP BY status")
        counts = {str(r[0]): int(r[1]) for r in cur.fetchall()}
        cur.close()

        return {
            "tickets": tickets,
            "summary": {
                "total": sum(counts.values()),
                "pending_review": counts.get("PENDING_REVIEW", 0),
                "auto_accepted": counts.get("AUTO_ACCEPTED", 0),
                "resolved": counts.get("RESOLVED", 0),
            },
        }


def export_tickets_csv() -> str:
    """Export all tickets from PostgreSQL as a CSV string."""
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT * FROM tickets ORDER BY id DESC")
        rows = _fetchall_dicts(cur)
        cur.close()

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        [
            "id",
            "created_at",
            "updated_at",
            "query",
            "predicted_intent",
            "confidence",
            "uncertainty",
            "historical_rate",
            "review_score",
            "decision",
            "status",
            "is_correct",
            "corrected_intent",
            "reviewed_by",
            "reviewer_note",
            "pii_masked",
            "pii_types",
            "latency_ms",
        ]
    )
    for r in rows:
        writer.writerow(
            [
                r["id"],
                r["created_at"],
                r["updated_at"],
                r["query"],
                r["predicted_intent"],
                r["confidence"],
                r["uncertainty"],
                r["historical_rate"],
                r["review_score"],
                r["decision"],
                r["status"],
                "" if r["is_correct"] is None else bool(r["is_correct"]),
                r["corrected_intent"] or "",
                r["reviewed_by"] or "",
                r["reviewer_note"] or "",
                bool(r["pii_masked"]),
                r["pii_types"] or "",
                r["latency_ms"] if r["latency_ms"] is not None else "",
            ]
        )
    return buffer.getvalue()


# ---------- Audit Events ----------

def log_audit_event(event_type: str, details: dict[str, Any]) -> None:
    """Append a structured system audit event to PostgreSQL."""
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO audit_events (created_at, event_type, details_json) VALUES (%s, %s, %s)",
            (now, event_type, json.dumps(details, ensure_ascii=False)),
        )
        cur.close()


def list_audit_events(limit: int = 50) -> list[dict[str, Any]]:
    """Return recent system audit events from PostgreSQL."""
    safe_limit = max(1, min(int(limit), 200))
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            "SELECT id, created_at, event_type, details_json FROM audit_events ORDER BY id DESC LIMIT %s",
            (safe_limit,),
        )
        rows = _fetchall_dicts(cur)
        cur.close()

    events: list[dict[str, Any]] = []
    for r in rows:
        try:
            parsed = json.loads(r["details_json"])
        except json.JSONDecodeError:
            parsed = {}
        events.append(
            {
                "id": int(r["id"]),
                "created_at": r["created_at"],
                "event_type": r["event_type"],
                "details": parsed,
            }
        )
    return events


# ---------- Feedback History, Corrections & App KV (Cloud-Persistent) ----------

def db_load_feedback_history() -> dict[str, dict[str, int]]:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT intent_name, total_reviewed, total_wrong FROM feedback_history")
        rows = cur.fetchall()
        cur.close()
    return {
        str(r[0]): {"total_reviewed": max(0, int(r[1])), "total_wrong": max(0, int(r[2]))}
        for r in rows
    }


def db_save_feedback_history(history: dict[str, dict[str, int]]) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        for intent, stats in history.items():
            cur.execute(
                """
                INSERT INTO feedback_history (intent_name, total_reviewed, total_wrong, updated_at)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (intent_name) DO UPDATE SET
                    total_reviewed = EXCLUDED.total_reviewed,
                    total_wrong = EXCLUDED.total_wrong,
                    updated_at = EXCLUDED.updated_at
                """,
                (
                    intent,
                    max(0, int(stats.get("total_reviewed", 0))),
                    max(0, int(stats.get("total_wrong", 0))),
                    now,
                ),
            )
        cur.close()


def db_load_corrections_log() -> list[dict[str, Any]]:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            SELECT timestamp, query, predicted_intent, is_correct, corrected_intent,
                   source, reviewed_by, confidence, uncertainty, historical_rate_before,
                   review_score, decision
            FROM corrections_log
            ORDER BY id ASC
            """
        )
        rows = _fetchall_dicts(cur)
        cur.close()
    return rows


def db_append_correction_entry(entry: dict[str, Any]) -> None:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO corrections_log (
                timestamp, query, predicted_intent, is_correct, corrected_intent,
                source, reviewed_by, confidence, uncertainty, historical_rate_before,
                review_score, decision
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (
                str(entry.get("timestamp", datetime.now(timezone.utc).isoformat())),
                str(entry.get("query", "")),
                str(entry.get("predicted_intent", "")),
                bool(entry.get("is_correct", False)),
                entry.get("corrected_intent"),
                entry.get("source"),
                entry.get("reviewed_by"),
                entry.get("confidence"),
                entry.get("uncertainty"),
                entry.get("historical_rate_before"),
                entry.get("review_score"),
                entry.get("decision"),
            ),
        )
        cur.close()


def db_reset_feedback_stores() -> None:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("DELETE FROM feedback_history")
        cur.execute("DELETE FROM corrections_log")
        cur.close()


def db_get_kv(key: str, default: Any) -> Any:
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute("SELECT value_json FROM app_kv WHERE key = %s", (key,))
        row = cur.fetchone()
        cur.close()
    if row is None:
        return default
    try:
        return json.loads(row[0])
    except (json.JSONDecodeError, TypeError):
        return default


def db_set_kv(key: str, value: Any) -> None:
    now = datetime.now(timezone.utc).isoformat()
    with _connect() as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO app_kv (key, value_json, updated_at)
            VALUES (%s, %s, %s)
            ON CONFLICT (key) DO UPDATE SET
                value_json = EXCLUDED.value_json,
                updated_at = EXCLUDED.updated_at
            """,
            (key, json.dumps(value, ensure_ascii=False), now),
        )
        cur.close()
