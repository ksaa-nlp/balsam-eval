import base64

import pytest
from hypothesis import given
from hypothesis import strategies as st

from src.core.config import EvalConfig
from src.core.helpers import normalize_string, sanitize_config_name


REMOTE_FIELDS = {
    "api_host": "https://backend.example",
    "finalize_token": "token",
    "job_id": "12",
    "adapter": "openai",
    "model_name": "model",
    "bucket": "bucket",
    "media_object_prefix": "development",
    "results_path": "results",
    "pool_files": ["pool.json"],
}


def test_from_env_parses_scalar_and_csv_values(monkeypatch):
    monkeypatch.setenv("MODEL", "gpt-test")
    monkeypatch.setenv("ADAPTER", "openai")
    monkeypatch.setenv("POOL_FILES", " one.json, ,two.json ")
    monkeypatch.setenv("MEDIA_OBJECT_PREFIX", "trusted/media")
    monkeypatch.setenv("JUDGE_MODEL", "judge-a,judge-b")

    config = EvalConfig.from_env()

    assert config.model_name == "gpt-test"
    assert config.adapter == "openai"
    assert config.pool_files == ["one.json", "two.json"]
    assert config.media_object_prefix == "trusted/media"
    assert config.llm_judge == ["judge-a", "judge-b"]


def test_judge_prompt_is_decoded_from_env(monkeypatch):
    rubric = "قيّم الدقة\nCost: $5"
    monkeypatch.setenv("JUDGE_PROMPT_B64", base64.b64encode(rubric.encode()).decode())
    assert EvalConfig.from_env().get_judge_prompt() == rubric

    monkeypatch.delenv("JUDGE_PROMPT_B64")
    assert EvalConfig.from_env().get_judge_prompt() is None


@pytest.mark.parametrize("value", ["not base64!", base64.b64encode(b"\xff\xfe").decode()])
def test_judge_prompt_rejects_an_unreadable_value(value):
    with pytest.raises(ValueError, match="JUDGE_PROMPT_B64"):
        EvalConfig(judge_prompt_b64=value).get_judge_prompt()


@pytest.mark.parametrize("field", REMOTE_FIELDS)
def test_validate_remote_reports_each_missing_field(field):
    values = REMOTE_FIELDS.copy()
    values[field] = [] if field == "pool_files" else ""
    config = EvalConfig(**values)

    with pytest.raises(ValueError):
        config.validate_remote()


def test_validate_remote_accepts_complete_configuration():
    EvalConfig(**REMOTE_FIELDS).validate_remote()


@pytest.mark.parametrize(
    ("model", "adapter", "message"),
    [("", "openai", "MODEL is required"), ("model", "", "ADAPTER is required")],
)
def test_validate_local_requires_model_and_adapter(model, adapter, message):
    with pytest.raises(ValueError, match=message):
        EvalConfig(model_name=model, adapter=adapter).validate_local()


def test_model_args_include_only_configured_values():
    config = EvalConfig(
        model_name="model", base_url="https://default", api_key="secret"
    )

    assert config.get_model_args() == {
        "model": "model",
        "base_url": "https://default",
        "api_key": "secret",
        "num_concurrent": 8,
    }
    assert config.get_model_args("https://override") == {
        "model": "model",
        "base_url": "https://override",
        "api_key": "secret",
        "num_concurrent": 8,
    }


def test_performance_settings_parse_and_validate(monkeypatch):
    monkeypatch.setenv("EVAL_BATCH_SIZE", "4")
    monkeypatch.setenv("EVAL_CONCURRENCY", "6")
    monkeypatch.setenv("EVAL_BOOTSTRAP_ITERS", "12")

    config = EvalConfig.from_env()

    assert (config.batch_size, config.concurrency, config.bootstrap_iters) == (4, 6, 12)

    monkeypatch.setenv("EVAL_BATCH_SIZE", "0")
    with pytest.raises(ValueError, match="greater than zero"):
        EvalConfig.from_env()


@pytest.mark.parametrize(("raw", "expected"), [(None, "gcs"), ("", "gcs"), (" s3 ", "s3")])
def test_storage_provider_defaults_to_gcs_and_accepts_s3(monkeypatch, raw, expected):
    if raw is None:
        monkeypatch.delenv("STORAGE_PROVIDER", raising=False)
    else:
        monkeypatch.setenv("STORAGE_PROVIDER", raw)

    config = EvalConfig.from_env()

    assert config.storage_provider == expected
    EvalConfig(**REMOTE_FIELDS, storage_provider=expected).validate_remote()


def test_unknown_storage_provider_fails_remote_validation_but_still_loads(monkeypatch):
    monkeypatch.setenv("STORAGE_PROVIDER", "azure")

    config = EvalConfig.from_env()

    assert config.storage_provider == "azure"
    with pytest.raises(ValueError, match="STORAGE_PROVIDER must be 'gcs' or 's3'"):
        EvalConfig(**REMOTE_FIELDS, storage_provider="azure").validate_remote()


def test_evaluation_types_are_trimmed_and_empty_values_removed():
    config = EvalConfig(evaluation_types=" mcq, , generative ")

    assert config.get_evaluation_types_list() == ["mcq", "generative"]


def test_remote_detection_uses_any_remote_coordinate():
    assert not EvalConfig(model_name="m", adapter="a").is_remote_job()
    assert EvalConfig(job_id="1").is_remote_job()
    # POOL_FILES alone is the CLI's local file list, not a remote job (EV-S-001).
    assert not EvalConfig(pool_files=["pool.json"]).is_remote_job()
    assert EvalConfig(bucket="b", pool_files=["pool.json"]).is_remote_job()


def test_normalize_string_normalizes_and_makes_path_safe():
    assert normalize_string("  Ａ File.Name/Part\x00 ") == "a_file_name_part"
    assert len(normalize_string("x" * 300)) == 255


@given(st.text())
def test_normalize_string_always_produces_stable_path_component(value):
    normalized = normalize_string(value)

    assert len(normalized) <= 255
    assert not {"\x00", " ", ".", "/"} & set(normalized)
    assert normalize_string(normalized) == normalized


def test_sanitize_config_name_replaces_forbidden_characters():
    assert sanitize_config_name(r"a<b>c:d/e\f|g?h*i") == "a_b_c_d_e_f_g_h_i"


@given(st.text())
def test_sanitize_config_name_removes_forbidden_characters(value):
    sanitized = sanitize_config_name(value)

    assert not set("<>:/\\|?*") & set(sanitized)
    assert sanitize_config_name(sanitized) == sanitized
