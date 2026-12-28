"""Role-based staff authentication (Admin / Reviewer) backed by Cloud PostgreSQL."""

from __future__ import annotations

import os
import secrets
from functools import wraps
from typing import Any, Callable

from flask import jsonify, session
from werkzeug.security import check_password_hash, generate_password_hash

from .config import DATA_DIR
from .database import get_user_by_username, log_audit_event, seed_default_users, upsert_user


def get_or_create_secret_key() -> str:
    """Return SECRET_KEY from environment or persist a generated key inside data/."""
    env_key = os.environ.get("SECRET_KEY")
    if env_key:
        return env_key

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    key_path = DATA_DIR / ".secret_key"
    if key_path.exists():
        stored = key_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored

    generated = secrets.token_hex(32)
    key_path.write_text(generated, encoding="utf-8")
    return generated


def ensure_default_staff_accounts() -> None:
    """Seed pilot staff accounts and sync custom passwords from env vars if provided."""
    env_admin = os.environ.get("ADAPTREVIEW_ADMIN_PASS", "").strip()
    env_reviewer = os.environ.get("ADAPTREVIEW_REVIEWER_PASS", "").strip()

    seed_default_users(
        [
            ("admin", generate_password_hash(env_admin or "admin123"), "admin"),
            ("reviewer", generate_password_hash(env_reviewer or "review123"), "reviewer"),
        ]
    )

    # Sync custom passwords configured via .env or Render Environment Variables
    if env_admin:
        upsert_user("admin", generate_password_hash(env_admin), "admin")
    if env_reviewer:
        upsert_user("reviewer", generate_password_hash(env_reviewer), "reviewer")


def authenticate_user(username: str, password: str) -> dict[str, str] | None:
    """Verify staff credentials against PostgreSQL and return user profile on success."""
    cleaned = (username or "").strip().lower()
    if not cleaned or not password:
        return None
    record = get_user_by_username(cleaned)
    if record is None or not bool(record.get("is_active", True)):
        return None
    if not check_password_hash(record["password_hash"], password):
        return None
    return {
        "username": str(record["username"]),
        "role": str(record["role"]),
    }


def current_user() -> dict[str, str] | None:
    """Return currently authenticated staff user from Flask session."""
    user = session.get("user")
    if isinstance(user, dict) and "username" in user and "role" in user:
        return {"username": str(user["username"]), "role": str(user["role"])}
    return None


def require_roles(*allowed_roles: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator enforcing staff login and optional role restriction on API endpoints."""

    def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            user = current_user()
            if user is None:
                return jsonify({"error": "Staff sign-in required for this action."}), 401
            if allowed_roles and user["role"] not in allowed_roles:
                log_audit_event(
                    "unauthorized_role_attempt",
                    {"username": user["username"], "role": user["role"], "endpoint": fn.__name__},
                )
                return (
                    jsonify(
                        {
                            "error": f"Role '{user['role']}' lacks permission. Required: {', '.join(allowed_roles)}."
                        }
                    ),
                    403,
                )
            return fn(*args, **kwargs)

        return wrapper

    return decorator
