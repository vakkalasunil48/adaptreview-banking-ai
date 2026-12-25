"""PII detection and redaction before storing banking customer queries to PostgreSQL."""

from __future__ import annotations

import re
from typing import Any

_PII_PATTERNS: list[tuple[str, re.Pattern[str], str]] = [
    (
        "EMAIL",
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[EMAIL_REDACTED]",
    ),
    (
        "IBAN_OR_ACCOUNT",
        re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b"),
        "[ACCOUNT_REDACTED]",
    ),
    (
        "CARD_NUMBER",
        re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
        "[CARD_REDACTED]",
    ),
    (
        "ACCOUNT_REF",
        re.compile(r"\b(account|acct|a/c)\s*(?:no\.?|number|#|:)?\s*(\d{6,18})\b", re.IGNORECASE),
        r"\1 [ACCOUNT_REDACTED]",
    ),
    (
        "PIN_OR_CVV",
        re.compile(r"\b(pin|cvv|cvc|otp)\s*(?:is|code|#|:)?\s*(\d{3,8})\b", re.IGNORECASE),
        r"\1 [SECRET_REDACTED]",
    ),
    (
        "PHONE",
        re.compile(r"(?<!\d)(?:\+?\d{1,3}[ -]?)?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}(?!\d)"),
        "[PHONE_REDACTED]",
    ),
]


def redact_pii(text: str) -> dict[str, Any]:
    """Mask sensitive banking PII in a customer query without altering non-PII words."""
    redacted = text
    detected: list[str] = []

    for label, pattern, replacement in _PII_PATTERNS:
        new_text, count = pattern.subn(replacement, redacted)
        if count > 0:
            detected.append(label)
            redacted = new_text

    return {
        "redacted_query": redacted,
        "pii_masked": len(detected) > 0,
        "pii_types": detected,
    }
