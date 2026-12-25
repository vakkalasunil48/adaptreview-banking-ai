"""PostgreSQL-backed persistence helpers for feedback history, corrections, settings, and evaluations."""

from __future__ import annotations

from typing import Any

from .config import (
    DEFAULT_REVIEW_THRESHOLD,
    DEFAULT_W_HISTORY,
    DEFAULT_W_UNCERTAINTY,
)
from .database import (
    db_append_correction_entry,
    db_get_kv,
    db_load_corrections_log,
    db_load_feedback_history,
    db_reset_feedback_stores,
    db_save_feedback_history,
    db_set_kv,
)


def load_feedback_history() -> dict[str, dict[str, int]]:
    """Load per-intent human review counts from PostgreSQL."""
    return db_load_feedback_history()


def save_feedback_history(history: dict[str, dict[str, int]]) -> None:
    """Persist per-intent human review counts to PostgreSQL."""
    db_save_feedback_history(history)


def load_corrections_log() -> list[dict[str, Any]]:
    """Load persisted query verification and correction records from PostgreSQL."""
    return db_load_corrections_log()


def append_correction_entry(entry: dict[str, Any]) -> list[dict[str, Any]]:
    """Append a verified query review record to PostgreSQL."""
    db_append_correction_entry(entry)
    return db_load_corrections_log()


def reset_feedback_stores() -> None:
    """Reset both feedback_history and corrections_log in PostgreSQL."""
    db_reset_feedback_stores()


def load_settings() -> dict[str, float]:
    """Load review gate weights and threshold from PostgreSQL with paper defaults."""
    defaults = {
        "w_uncertainty": DEFAULT_W_UNCERTAINTY,
        "w_history": DEFAULT_W_HISTORY,
        "review_threshold": DEFAULT_REVIEW_THRESHOLD,
    }
    raw = db_get_kv("gate_settings", defaults)
    if not isinstance(raw, dict):
        return defaults
    return {
        "w_uncertainty": float(raw.get("w_uncertainty", DEFAULT_W_UNCERTAINTY)),
        "w_history": float(raw.get("w_history", DEFAULT_W_HISTORY)),
        "review_threshold": float(raw.get("review_threshold", DEFAULT_REVIEW_THRESHOLD)),
    }


def save_settings(settings: dict[str, float]) -> dict[str, float]:
    """Persist review gate weights and threshold to PostgreSQL."""
    db_set_kv("gate_settings", settings)
    return settings


def load_evaluation_cache() -> dict[str, Any] | None:
    """Load cached Section IV.C evaluation report from PostgreSQL if present."""
    data = db_get_kv("evaluation_cache", None)
    return data if isinstance(data, dict) else None


def save_evaluation_cache(report: dict[str, Any]) -> None:
    """Persist Section IV.C evaluation report to PostgreSQL."""
    db_set_kv("evaluation_cache", report)
