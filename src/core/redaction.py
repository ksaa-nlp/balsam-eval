"""Redact credentials from log lines and error messages.

Provider SDK errors and echoed replies can contain the user's API key, a key
in a URL query string (e.g. Azure ``?api-key=``), URL userinfo or the finalize
bearer token. Everything the runner logs or reports to the backend goes
through ``redact`` so those values never reach Cloud Logging or the job row.
"""

from __future__ import annotations

import json
import logging
import os
import re
from typing import Iterable
from urllib.parse import quote, quote_plus, urlsplit, urlunsplit

PLACEHOLDER = "[REDACTED]"

# Shorter values are placeholders such as vLLM's "EMPTY"; scrubbing them would rewrite data.
MIN_SECRET_LENGTH = 8

# Env vars whose values are always secrets (CSV lists are split).
_SECRET_ENV_NAMES = ("API_KEY", "JUDGE_API_KEY", "FINALIZE_TOKEN")
_SECRET_ENV_SUFFIXES = ("_API_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_SECRET_KEY")

_PATTERNS = (
    # Authorization headers / bearer tokens
    re.compile(r"(?i)\b(bearer|basic)\s+[A-Za-z0-9._~+/=-]{8,}"),
    # key=value pairs in query strings, JSON or headers
    re.compile(
        r"(?i)((?<![A-Za-z0-9])(?:api[-_]?key|access[-_]?token|auth[-_]?token|token|secret|password|"
        r"x-api-key|x-goog-api-key|key)\"?\s*[:=]\s*\"?)[^\s\"'&,;}]{6,}"
    ),
    # URL userinfo: scheme://user:pass@host
    re.compile(r"(?i)\b([a-z][a-z0-9+.-]*://)[^/\s:@]+:[^/\s@]+@"),
    # Well-known key formats
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{20,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{20,}"),
)


def _value_forms(value: str) -> set[str]:
    return {
        value,
        json.dumps(value)[1:-1],
        quote(value, safe=""),
        quote_plus(value),
    }


def collect_env_secrets(environ: dict[str, str] | None = None) -> list[str]:
    """Return secret values found in the environment, longest first."""
    env = os.environ if environ is None else environ
    values: set[str] = set()
    for name, raw in env.items():
        upper = name.upper()
        if upper not in _SECRET_ENV_NAMES and not upper.endswith(_SECRET_ENV_SUFFIXES):
            continue
        for part in (raw or "").split(","):
            part = part.strip()
            if len(part) >= MIN_SECRET_LENGTH:
                values.update(_value_forms(part))
    return sorted(values, key=len, reverse=True)


def redact(text: str, secrets: Iterable[str] | None = None) -> str:
    """Return ``text`` with known secret values and credential patterns masked."""
    if not text:
        return text
    for secret in collect_env_secrets() if secrets is None else secrets:
        if secret:
            text = text.replace(secret, PLACEHOLDER)
    text = _PATTERNS[0].sub(lambda m: f"{m.group(1)} {PLACEHOLDER}", text)
    text = _PATTERNS[1].sub(lambda m: f"{m.group(1)}{PLACEHOLDER}", text)
    text = _PATTERNS[2].sub(lambda m: f"{m.group(1)}{PLACEHOLDER}@", text)
    for pattern in _PATTERNS[3:]:
        text = pattern.sub(PLACEHOLDER, text)
    return text


def safe_url(url: str | None) -> str:
    """Return ``url`` without userinfo and query string, for logging."""
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return PLACEHOLDER
    host = parts.hostname or ""
    netloc = f"{host}:{parts.port}" if parts.port else host
    return urlunsplit((parts.scheme, netloc, parts.path, "", ""))


class SecretRedactionFilter(logging.Filter):
    """Logging filter that redacts secrets from messages and tracebacks."""

    def filter(self, record: logging.LogRecord) -> bool:
        secrets = collect_env_secrets()
        try:
            message = record.getMessage()
        except Exception:  # pylint: disable=broad-exception-caught
            return True
        record.msg, record.args = redact(message, secrets), ()
        if record.exc_info:
            # The formatter renders exc_info after filters run, so render and redact it here.
            record.exc_text = redact(
                logging.Formatter().formatException(record.exc_info), secrets
            )
            record.exc_info = None
        elif record.exc_text:
            record.exc_text = redact(record.exc_text, secrets)
        return True
