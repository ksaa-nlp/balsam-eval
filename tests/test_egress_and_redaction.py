"""SSRF guard (NCA-EV-004) and secret redaction (NCA-EV-007)."""

import base64
import json
import logging

import pytest

from src.core import egress
from src.core.egress import EgressRefused, check_url, guard_url
from src.core.redaction import SecretRedactionFilter, collect_env_secrets, redact, safe_url


@pytest.mark.parametrize(
    "url",
    [
        "http://169.254.169.254/computeMetadata/v1/",
        "http://metadata.google.internal/",
        "http://localhost:8080/v1",
        "http://127.0.0.1:11434/v1",
        "http://10.0.0.5/v1",
        "http://192.168.1.1/v1",
        "http://[::1]/v1",
        "http://[::ffff:169.254.169.254]/",
        "file:///etc/passwd",
        "gopher://example.com/",
        "https://user:pass@api.example.com/v1",
        "https:///v1",
    ],
)
def test_check_url_refuses_non_public_targets(url):
    with pytest.raises(EgressRefused):
        check_url(url)


def test_check_url_refuses_host_names_resolving_to_private_addresses():
    with pytest.raises(EgressRefused, match="non-public"):
        check_url("https://evil.example/v1", resolver=lambda _h: ["8.8.8.8", "10.1.2.3"])


def test_check_url_accepts_public_hosts():
    check_url("https://api.openai.com/v1/chat/completions", resolver=lambda _h: ["104.18.6.192"])
    check_url("http://8.8.8.8/v1")


def test_guard_url_override_and_empty(monkeypatch):
    guard_url(None)
    guard_url("")
    with pytest.raises(EgressRefused):
        guard_url("http://localhost:25090/v1")
    monkeypatch.setenv(egress.ALLOW_PRIVATE_ENV, "1")
    guard_url("http://localhost:25090/v1")


def test_judge_base_url_is_guarded(monkeypatch):
    from src.metrics import llm_judge_metric

    configs = [{"model": "m", "provider": "openai", "baseUrl": "http://169.254.169.254/v1"}]
    monkeypatch.setenv(
        "JUDGE_CONFIGS_B64", base64.b64encode(json.dumps(configs).encode()).decode()
    )
    with pytest.raises(EgressRefused, match="baseUrl"):
        llm_judge_metric._get_judge_configs()


def test_redact_masks_env_secrets_and_credential_patterns(monkeypatch):
    monkeypatch.setenv("API_KEY", "abcd1234efgh5678")
    monkeypatch.setenv("JUDGE_API_KEY", "judgekey-aaaa,judgekey-bbbb")
    monkeypatch.setenv("FINALIZE_TOKEN", "eyJhbGciOi.payload.sig")
    text = (
        "key abcd1234efgh5678 / abcd1234efgh5678 url-encoded judgekey-bbbb "
        "Authorization: Bearer eyJhbGciOi.payload.sig "
        "https://x.azure.com/v1?api-key=zzzzzzzzzz&v=1 sk-proj-ABCDEFGHIJKLMNOPQRST "
        "AIzaSyA-1234567890abcdefghijklmnopqrstu"
    )
    out = redact(text)
    for secret in (
        "abcd1234efgh5678",
        "judgekey-bbbb",
        "eyJhbGciOi.payload.sig",
        "zzzzzzzzzz",
        "sk-proj-ABCDEFGHIJKLMNOPQRST",
        "AIzaSyA-1234567890abcdefghijklmnopqrstu",
    ):
        assert secret not in out
    assert "&v=1" in out


def test_redact_leaves_short_placeholders_and_plain_text(monkeypatch):
    monkeypatch.setenv("API_KEY", "EMPTY")
    assert collect_env_secrets() == []
    assert redact("Found 3 items; max_tokens=2048 EMPTY") == "Found 3 items; max_tokens=2048 EMPTY"


def test_safe_url_drops_userinfo_and_query():
    assert safe_url("https://u:p@host:8443/v1?api-key=x#f") == "https://host:8443/v1"
    assert safe_url(None) == ""


def test_redaction_filter_scrubs_messages_and_tracebacks(monkeypatch):
    monkeypatch.setenv("API_KEY", "topsecret-0000-1111")
    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "got %s", ("topsecret-0000-1111",), None)
    try:
        raise RuntimeError("boom topsecret-0000-1111")
    except RuntimeError:
        import sys

        record.exc_info = sys.exc_info()

    assert SecretRedactionFilter().filter(record)
    assert record.getMessage() == "got [REDACTED]"
    assert "topsecret" not in record.exc_text
    assert record.exc_info is None
