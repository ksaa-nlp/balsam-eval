"""Shared test isolation.

Tests must not depend on the developer's shell or ``.env`` (EV-T-001): an
``IS_REASONING=1`` or a real provider key in the environment changed results
and could make tests call real providers.
"""

import logging
import os

import pytest

_ISOLATED_ENV = (
    "IS_REASONING",
    "MAX_TOKENS",
    "TEMPERATURE",
    "API_KEY",
    "BASE_URL",
    "MODEL",
    "ADAPTER",
    "POOL_FILES",
    "API_HOST",
    "FINALIZE_TOKEN",
    "JOB_ID",
    "EVALUATION_ID",
    "BENCHMARK_ID",
    "BENCHMARK_VERSION_ID",
    "CATEGORY",
    "GCLOUD_BUCKET",
    "RESULTS_PATH",
    "MEDIA_OBJECT_PREFIX",
    "EVALUATION_TYPES",
    "MODALITIES",
    "EVAL_EGRESS_ALLOW_PRIVATE",
)
_ISOLATED_PREFIXES = ("JUDGE_",)
_ISOLATED_SUFFIXES = ("_API_KEY", "_TOKEN")


@pytest.fixture(autouse=True)
def _isolate_environment(monkeypatch):
    for name in list(os.environ):
        if (
            name in _ISOLATED_ENV
            or name.startswith(_ISOLATED_PREFIXES)
            or name.endswith(_ISOLATED_SUFFIXES)
        ):
            monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch):
    """Egress checks resolve host names; keep tests hermetic with a public fake."""
    from src.core import egress  # pylint: disable=import-outside-toplevel

    monkeypatch.setattr(egress, "_system_resolver", lambda _host: ["93.184.216.34"])


@pytest.fixture(autouse=True)
def _drop_runner_log_handlers():
    """``run._setup_logging`` adds a root handler bound to the current stdout."""
    root = logging.getLogger()
    level = root.level
    yield
    root.setLevel(level)
    for handler in list(root.handlers):
        if getattr(handler, "_balsam_handler", False):
            root.removeHandler(handler)
