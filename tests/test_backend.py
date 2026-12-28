"""Bank Pilot verification tests (PostgreSQL SQL compatibility, PII masking, and RBAC)."""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import adapt_review.auth as auth_mod
import adapt_review.database as db_mod
import app as flask_app


class _PgCompatCursor:
    """Translates PostgreSQL %s placeholders and DDL into in-memory SQLite for offline tests."""

    def __init__(self, inner: sqlite3.Cursor) -> None:
        self._inner = inner

    def execute(self, sql: str, params: tuple[Any, ...] | list[Any] = ()) -> _PgCompatCursor:
        translated = sql.replace("SERIAL PRIMARY KEY", "INTEGER PRIMARY KEY AUTOINCREMENT")
        translated = translated.replace("%s", "?")
        translated = re.sub(r"\bTRUE\b", "1", translated)
        translated = re.sub(r"\bFALSE\b", "0", translated)
        self._inner.execute(translated, params)
        return self

    @property
    def description(self) -> Any:
        return self._inner.description

    def fetchone(self) -> Any:
        return self._inner.fetchone()

    def fetchall(self) -> list[Any]:
        return self._inner.fetchall()

    def close(self) -> None:
        self._inner.close()


class _PgCompatConn:
    def __init__(self) -> None:
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)

    def cursor(self) -> _PgCompatCursor:
        return _PgCompatCursor(self._conn.cursor())

    def commit(self) -> None:
        self._conn.commit()

    def rollback(self) -> None:
        self._conn.rollback()

    def close(self) -> None:
        self._conn.close()


class PostgresBankPilotTestCase(unittest.TestCase):
    """Verify PostgreSQL queries, PII masking, RBAC, ticket lifecycle, optimizer, and CSV export."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        auth_mod.DATA_DIR = Path(cls._tmpdir.name)

        cls._prev_admin_pass = os.environ.get("ADAPTREVIEW_ADMIN_PASS")
        cls._prev_rev_pass = os.environ.get("ADAPTREVIEW_REVIEWER_PASS")

        if os.environ.get("TEST_POSTGRES_LIVE") != "1":
            os.environ["ADAPTREVIEW_ADMIN_PASS"] = "admin123"
            os.environ["ADAPTREVIEW_REVIEWER_PASS"] = "review123"
            cls._compat_conn = _PgCompatConn()
            db_mod._CONN = None
            db_mod._open_pg_connection = lambda: cls._compat_conn

        flask_app.engine.initialize()
        cls.admin_pass = os.environ.get("ADAPTREVIEW_ADMIN_PASS", "admin123")
        cls.reviewer_pass = os.environ.get("ADAPTREVIEW_REVIEWER_PASS", "review123")
        cls.client = flask_app.app.test_client()

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._prev_admin_pass is None:
            os.environ.pop("ADAPTREVIEW_ADMIN_PASS", None)
        else:
            os.environ["ADAPTREVIEW_ADMIN_PASS"] = cls._prev_admin_pass
        if cls._prev_rev_pass is None:
            os.environ.pop("ADAPTREVIEW_REVIEWER_PASS", None)
        else:
            os.environ["ADAPTREVIEW_REVIEWER_PASS"] = cls._prev_rev_pass
        db_mod._CONN = None
        if hasattr(cls, "_compat_conn"):
            cls._compat_conn.close()
        cls._tmpdir.cleanup()

    def setUp(self) -> None:
        self.client.post("/api/auth/logout", json={})

    def test_health_reports_postgresql_and_guardrails(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")
        self.assertEqual(data["database"], "postgresql")
        self.assertTrue(data["pii_redaction_enabled"])
        self.assertTrue(data["rbac_enabled"])
        self.assertEqual(data["num_intents"], 77)

    def test_pii_redaction_and_ticket_creation(self) -> None:
        res = self.client.post(
            "/api/predict",
            json={
                "query": "My card 4532-1234-5678-9010 is blocked, email user@bank.com or call 9876543210"
            },
        )
        self.assertEqual(res.status_code, 200)
        pred = res.get_json()
        self.assertTrue(pred["pii_masked"])
        self.assertIn("CARD_NUMBER", pred["pii_types"])
        self.assertIn("EMAIL", pred["pii_types"])
        self.assertIn("PHONE", pred["pii_types"])
        self.assertNotIn("4532-1234-5678-9010", pred["query"])
        self.assertNotIn("user@bank.com", pred["query"])
        self.assertIsNotNone(pred["ticket_id"])

        tickets_res = self.client.get("/api/tickets")
        self.assertEqual(tickets_res.status_code, 200)
        self.assertGreaterEqual(tickets_res.get_json()["summary"]["total"], 1)

    def test_rbac_and_ticket_resolution(self) -> None:
        pred = self.client.post(
            "/api/predict",
            json={"query": "My card was lost at the airport"},
        ).get_json()

        self.assertEqual(
            self.client.post(
                f"/api/tickets/{pred['ticket_id']}/resolve",
                json={"is_correct": True},
            ).status_code,
            401,
        )
        self.assertEqual(self.client.get("/api/export/tickets.csv").status_code, 401)

        login_rev = self.client.post(
            "/api/auth/login",
            json={"username": "reviewer", "password": self.reviewer_pass},
        )
        self.assertEqual(login_rev.status_code, 200)

        resolve_res = self.client.post(
            f"/api/tickets/{pred['ticket_id']}/resolve",
            json={
                "is_correct": False,
                "corrected_intent": "lost_or_stolen_card",
                "reviewer_note": "Verified in Postgres pilot test",
            },
        )
        self.assertEqual(resolve_res.status_code, 200)
        self.assertEqual(resolve_res.get_json()["reviewed_by"], "reviewer")

        csv_res = self.client.get("/api/export/tickets.csv")
        self.assertEqual(csv_res.status_code, 200)
        self.assertIn("text/csv", csv_res.content_type)

        self.assertEqual(
            self.client.post(
                "/api/optimize-threshold",
                json={"target_error_capture": 0.90, "threshold_step": 0.01},
            ).status_code,
            403,
        )

    def test_admin_optimizer_and_audit_logs(self) -> None:
        login_admin = self.client.post(
            "/api/auth/login",
            json={"username": "admin", "password": self.admin_pass},
        )
        self.assertEqual(login_admin.status_code, 200)

        opt_res = self.client.post(
            "/api/optimize-threshold",
            json={"target_error_capture": 0.90, "threshold_step": 0.01},
        )
        self.assertEqual(opt_res.status_code, 200)
        self.assertGreaterEqual(opt_res.get_json()["achieved_error_capture"], 0.90)

        audit_res = self.client.get("/api/audit-logs")
        self.assertEqual(audit_res.status_code, 200)
        self.assertGreaterEqual(len(audit_res.get_json()["events"]), 1)

    def test_validation_rejects_bad_inputs(self) -> None:
        self.assertEqual(self.client.post("/api/predict", json={"query": "   "}).status_code, 400)
        self.client.post("/api/auth/login", json={"username": "reviewer", "password": self.reviewer_pass})
        bad_fb = self.client.post(
            "/api/feedback",
            json={
                "query": "My card is blocked",
                "predicted_intent": "pin_blocked",
                "is_correct": False,
                "corrected_intent": "not_a_real_intent",
            },
        )
        self.assertEqual(bad_fb.status_code, 400)


if __name__ == "__main__":
    unittest.main(verbosity=2)
