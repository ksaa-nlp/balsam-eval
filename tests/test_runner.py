import base64
import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest
import requests

import run
from src.core.config import EvalConfig
from src.db_operations import JobOutcome


def test_resolve_pool_files_returns_remote_sources_unchanged():
    config = EvalConfig(pool_files=["one.json", "nested/two.json"])

    assert run.resolve_pool_files(config) == ["one.json", "nested/two.json"]


def test_resolve_pool_files_discovers_only_source_json(monkeypatch, tmp_path):
    tasks = tmp_path / "tasks"
    tasks.mkdir()
    for name in ("b.json", "a.json", "a_test.json", "b_dev.json", "notes.txt"):
        (tasks / name).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(run, "TASKS_DIR", str(tasks))

    assert run.resolve_pool_files(EvalConfig()) == [
        str(tasks / "a.json"),
        str(tasks / "b.json"),
    ]


def test_resolve_pool_files_handles_missing_directory(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "TASKS_DIR", str(tmp_path / "missing"))

    assert run.resolve_pool_files(EvalConfig()) == []


def test_slugify_source_is_stable_and_avoids_basename_collisions():
    first = run._slugify_source("category-a/data.json")
    second = run._slugify_source("category-b/data.json")

    assert first == run._slugify_source("category-a/data.json")
    assert first.startswith("data-")
    assert first != second


def test_materialise_local_file_normalises_legacy_payload(monkeypatch, tmp_path):
    temp = tmp_path / "temp"
    source = tmp_path / "pool.json"
    source.write_text(
        json.dumps({"task": 4, "category": 9, "json": {"samples": [1]}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(run, "TEMP_DIR", str(temp))

    stem = run._materialise_pool_file(str(source), False, None)

    materialised = json.loads((temp / f"{stem}.json").read_text(encoding="utf-8"))
    assert materialised == {"samples": [1], "task": 4, "category": 9}


def test_materialise_remote_downloads_and_requires_bucket(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "TEMP_DIR", str(tmp_path))
    download = Mock(
        side_effect=lambda **kwargs: Path(kwargs["dest_path"]).write_text(
            '{"samples": []}', encoding="utf-8"
        )
    )
    monkeypatch.setattr(run, "download_pool_file", download)

    stem = run._materialise_pool_file("pools/data.json", True, "bucket", "s3")

    download.assert_called_once_with(
        bucket="bucket",
        object_path="pools/data.json",
        dest_path=str(tmp_path / f"{stem}.json"),
        provider="s3",
    )
    with pytest.raises(ValueError, match="GCLOUD_BUCKET"):
        run._materialise_pool_file("pools/data.json", True, None)


def test_evaluate_one_file_exports_media_and_runs_job(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "TEMP_DIR", str(tmp_path))
    monkeypatch.setattr(run, "RESULTS_DIR", str(tmp_path / "results"))
    monkeypatch.setattr(run, "_materialise_pool_file", lambda *_args: "pool-stem")
    for split in ("test", "dev"):
        (tmp_path / f"exported_{split}.json").write_text("[]", encoding="utf-8")

    dataset = Mock()
    dataset.file_name = "exported"
    dataset.name = "generated-task"
    dataset.category_id = "cat"
    dataset.task_id = "task"
    dataset_type = Mock(return_value=dataset)
    monkeypatch.setattr(run, "LMHDataset", dataset_type)
    images = Mock()
    audio = Mock()
    monkeypatch.setattr(run, "copy_images_to_temp", images)
    monkeypatch.setattr(run, "copy_audio_to_temp", audio)
    job = Mock(return_value="/results/result.json")
    job_type = Mock(return_value=job)
    monkeypatch.setattr(run, "_create_evaluation_job", job_type)
    config = EvalConfig(
        bucket="media-bucket",
        category_id="fallback",
        media_object_prefix="authoritative-prefix",
        storage_provider="s3",
    )

    result = run._evaluate_one_file(
        source="remote/pool.json",
        is_remote=True,
        config=config,
        processed_adapter="adapter",
        model_args={"model": "m"},
    )

    assert result == ("/results/result.json", "pool-stem.json")
    dataset_type.assert_called_once_with("pool-stem", directory=str(tmp_path))
    dataset.export.assert_called_once_with()
    expected_splits = [str(tmp_path / f"exported_{name}.json") for name in ("test", "dev")]
    assert images.call_args_list == [
        call(
            path,
            str(tmp_path),
            bucket="media-bucket",
            object_prefix="authoritative-prefix",
            provider="s3",
        )
        for path in expected_splits
    ]
    assert audio.call_args_list == [
        call(
            path,
            str(tmp_path),
            bucket="media-bucket",
            object_prefix="authoritative-prefix",
            provider="s3",
        )
        for path in expected_splits
    ]
    job_type.assert_called_once_with(
        task_name="generated-task",
        category="cat",
        task_id="task",
        source_pool_path="remote/pool.json",
        adapter="adapter",
        model_args={"model": "m"},
        model=None,
        batch_size=8,
        bootstrap_iters=100000,
        result_filename="pool-stem.json",
        results_dir=str(tmp_path / "results"),
    )
    job.assert_called_once_with()


@pytest.mark.parametrize(
    ("rubric", "expected"),
    [("Category rubric", ["Category rubric", "Item prompt"]), (None, ["File prompt", "Item prompt"])],
)
def test_evaluate_one_file_puts_the_category_rubric_on_items(
    monkeypatch, tmp_path, rubric, expected
):
    source = tmp_path / "pool.json"
    source.write_text(
        json.dumps({
            "task": "t",
            "category": "c",
            "metric": "llm_as_judge",
            "custom_prompt": "File prompt",
            "data": {"test": [
                {"id": "1", "input": "q", "output": "a"},
                {"id": "2", "input": "q", "output": "a", "custom_prompt": "Item prompt"},
            ]},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(run, "TEMP_DIR", str(tmp_path / "temp"))
    monkeypatch.setattr(run, "_create_evaluation_job", Mock(return_value=Mock(return_value="r")))
    encoded = base64.b64encode(rubric.encode()).decode() if rubric else None

    run._evaluate_one_file(
        source=str(source),
        is_remote=False,
        config=EvalConfig(judge_prompt_b64=encoded),
        processed_adapter="adapter",
        model_args={},
    )

    (exported,) = (tmp_path / "temp").glob("*_test.json")
    items = json.loads(exported.read_text(encoding="utf-8"))
    assert [item["custom_prompt"] for item in items] == expected


def test_try_finalize_skips_local_and_localhost(monkeypatch):
    finalize = Mock()
    monkeypatch.setattr(run, "finalize_job", finalize)

    assert run._try_finalize(EvalConfig(), JobOutcome.SUCCEEDED)
    assert run._try_finalize(EvalConfig(api_host="http://localhost:8000"), JobOutcome.FAILED)
    finalize.assert_not_called()


def test_try_finalize_truncates_error_and_swallows_backend_failure(monkeypatch):
    finalize = Mock(side_effect=RuntimeError("offline"))
    monkeypatch.setattr(run, "finalize_job", finalize)
    config = EvalConfig(
        api_host="https://api.example/", finalize_token="token", job_id="7"
    )

    assert not run._try_finalize(config, JobOutcome.FAILED, "x" * 5000)
    assert len(finalize.call_args.kwargs["error"]) == 4000
    assert finalize.call_args.kwargs["outcome"] is JobOutcome.FAILED


def test_try_finalize_leaves_an_undelivered_report_in_storage(monkeypatch):
    monkeypatch.setattr(run, "finalize_job", Mock(side_effect=RuntimeError("unreachable")))
    for name, value in {"REPORTS_BUCKET": "bucket", "REPORTS_PATH": "uat/runner-reports",
                        "BUILD_ID": "runner:1", "STORAGE_PROVIDER": "s3"}.items():
        monkeypatch.setenv(name, value)
    stored = {}

    def upload(bucket, local_path, object_path, provider):
        with open(local_path, encoding="utf-8") as handle:
            stored[(provider, bucket, object_path)] = json.load(handle)

    monkeypatch.setattr("src.core.helpers.upload_result_file", upload)
    config = EvalConfig(api_host="https://api.example", finalize_token="token", job_id="7")

    assert not run._try_finalize(config, JobOutcome.FAILED, "1 of 2", ["a.json"], "CODE", 2)
    assert stored == {("s3", "bucket", "uat/runner-reports/runner:1"): {
        "outcome": "failed", "error": "1 of 2", "code": "CODE",
        "failed_pool_files": ["a.json"], "total_pool_files": 2,
    }}


def _remote_config():
    return EvalConfig(
        api_host="https://api.example",
        finalize_token="token",
        job_id="7",
        adapter="openai",
        model_name="model",
        bucket="bucket",
        media_object_prefix="development",
        results_path="results/path/",
        pool_files=["one.json", "two.json"],
    )


def test_run_remote_evaluates_uploads_all_and_finalizes(monkeypatch):
    config = _remote_config()
    config.storage_provider = "s3"
    monkeypatch.setattr(run.EvalConfig, "from_env", Mock(return_value=config))
    for name in (
        "_setup_logging",
        "setup_directories",
        "copy_multimodal_utils_to_temp",
        "copy_metrics_combined_to_temp",
        "set_api_key_for_adapter",
        "_log_job_start",
        "_log_job_end",
    ):
        monkeypatch.setattr(run, name, Mock())
    monkeypatch.setattr(run, "process_adapter_and_url", Mock(return_value=("processed", "url")))
    model = Mock()
    create_model = Mock(return_value=model)
    monkeypatch.setattr(run, "_create_evaluation_model", create_model)
    evaluate = Mock(side_effect=[("/tmp/one", "one-result.json"), ("/tmp/two", "two-result.json")])
    monkeypatch.setattr(run, "_evaluate_one_file", evaluate)
    upload = Mock()
    finalize = Mock(return_value=True)
    monkeypatch.setattr(run, "upload_result_file", upload)
    monkeypatch.setattr(run, "_try_finalize", finalize)

    assert run._run() == 0
    create_model.assert_called_once_with("processed", config.get_model_args("url"), 8)
    assert all(item.kwargs["model"] is model for item in evaluate.call_args_list)
    assert upload.call_args_list == [
        call(bucket="bucket", local_path="/tmp/one", object_path="results/path/one-result.json", provider="s3"),
        call(bucket="bucket", local_path="/tmp/two", object_path="results/path/two-result.json", provider="s3"),
    ]
    finalize.assert_called_once_with(config, JobOutcome.SUCCEEDED)


def test_run_reports_no_files_and_evaluation_failure(monkeypatch):
    config = EvalConfig(model_name="model", adapter="adapter")
    monkeypatch.setattr(run.EvalConfig, "from_env", Mock(return_value=config))
    for name in (
        "_setup_logging",
        "setup_directories",
        "copy_multimodal_utils_to_temp",
        "copy_metrics_combined_to_temp",
        "set_api_key_for_adapter",
        "_log_job_start",
        "_log_job_end",
    ):
        monkeypatch.setattr(run, name, Mock())
    monkeypatch.setattr(run, "process_adapter_and_url", lambda *_args: ("adapter", None))
    monkeypatch.setattr(run, "_create_evaluation_model", Mock(return_value=Mock()))
    finalize = Mock(return_value=True)
    monkeypatch.setattr(run, "_try_finalize", finalize)
    monkeypatch.setattr(run, "resolve_pool_files", Mock(return_value=[]))

    assert run._run() == 1
    finalize.assert_called_once_with(config, JobOutcome.FAILED, "No pool files to evaluate.")

    monkeypatch.setattr(run, "resolve_pool_files", Mock(return_value=["bad.json"]))
    monkeypatch.setattr(run, "_evaluate_one_file", Mock(side_effect=ValueError("broken")))
    finalize.reset_mock()
    assert run._run() == 1
    # A single-file job keeps its specific runner error: no partial-failure code.
    finalize.assert_called_once_with(
        config,
        JobOutcome.FAILED,
        "bad.json: broken",
        ["bad.json"],
        code=None,
        total_pool_files=1,
    )


def _raised_from(message, cause):
    error = RuntimeError(message)
    error.__cause__ = cause
    return error


def _http_error(body):
    response = requests.Response()
    response.status_code = 400
    response._content = body
    return requests.HTTPError("400 Client Error", response=response)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (KeyError("visual"), "'visual'"),
        (
            _raised_from("a (1 of 2 failed)", _raised_from("a", ValueError("text refused"))),
            "a (1 of 2 failed): text refused",
        ),
        (
            _raised_from("400 Client Error (1 of 2 failed)", _http_error(b"no audio here")),
            "400 Client Error (1 of 2 failed): no audio here",
        ),
        (_http_error(b""), "400 Client Error"),
    ],
    ids=["no cause", "deepest cause", "provider reply", "empty provider reply"],
)
def test_error_text_includes_what_the_provider_answered(error, expected):
    assert run._error_text(error) == expected


def test_run_keeps_evaluating_and_uploading_after_one_file_fails(monkeypatch):
    """EVAL-002: one failing dataset must not discard the files that scored."""
    config = _remote_config()
    config.pool_files = ["cat/ok-1.json", "cat/bad.json", "cat/ok-2.json"]
    monkeypatch.setattr(run.EvalConfig, "from_env", Mock(return_value=config))
    for name in (
        "_setup_logging",
        "setup_directories",
        "copy_multimodal_utils_to_temp",
        "copy_metrics_combined_to_temp",
        "set_api_key_for_adapter",
        "_log_job_start",
        "_log_job_end",
    ):
        monkeypatch.setattr(run, name, Mock())
    monkeypatch.setattr(run, "process_adapter_and_url", Mock(return_value=("p", "https://x")))
    monkeypatch.setattr(run, "_create_evaluation_model", Mock(return_value=Mock()))
    evaluate = Mock(
        side_effect=[
            ("/tmp/1", "ok-1.json"),
            KeyError("'mcq' is undefined"),
            ("/tmp/2", "ok-2.json"),
        ]
    )
    monkeypatch.setattr(run, "_evaluate_one_file", evaluate)
    upload = Mock()
    finalize = Mock(return_value=True)
    monkeypatch.setattr(run, "upload_result_file", upload)
    monkeypatch.setattr(run, "_try_finalize", finalize)

    assert run._run() == 1
    assert evaluate.call_count == 3
    assert [c.kwargs["object_path"] for c in upload.call_args_list] == [
        "results/path/ok-1.json",
        "results/path/ok-2.json",
    ]
    finalize.assert_called_once()
    args = finalize.call_args.args
    assert args[1] is JobOutcome.FAILED
    assert args[2].startswith("1 of 3 pool files failed. bad.json: ")
    assert "cat/" not in args[2]
    assert args[3] == ["cat/bad.json"]
    # P3R-R2: a stable code and the total let the UI translate the message.
    assert finalize.call_args.kwargs["code"] == "EVALUATION_PARTIAL_POOL_FAILURE"
    assert finalize.call_args.kwargs["total_pool_files"] == 3


def test_run_refuses_private_base_url_in_remote_mode(monkeypatch):
    """NCA-EV-004: a user BASE_URL must not reach metadata/private hosts."""
    config = _remote_config()
    config.base_url = "http://169.254.169.254/computeMetadata/v1"
    monkeypatch.setattr(run.EvalConfig, "from_env", Mock(return_value=config))
    for name in (
        "_setup_logging",
        "setup_directories",
        "copy_multimodal_utils_to_temp",
        "copy_metrics_combined_to_temp",
        "set_api_key_for_adapter",
    ):
        monkeypatch.setattr(run, name, Mock())
    create_model = Mock()
    monkeypatch.setattr(run, "_create_evaluation_model", create_model)

    with pytest.raises(ValueError, match="BASE_URL address 169.254.169.254 is not public"):
        run._run()
    create_model.assert_not_called()

    monkeypatch.setenv("EVAL_EGRESS_ALLOW_PRIVATE", "1")
    monkeypatch.setattr(run, "resolve_pool_files", Mock(return_value=[]))
    monkeypatch.setattr(run, "_try_finalize", Mock(return_value=True))
    monkeypatch.setattr(run, "_log_job_start", Mock())
    assert run._run() == 1  # past the guard; fails only for lack of files


def test_try_finalize_skips_when_backend_coordinates_are_missing(monkeypatch):
    """EV-S-002: never build '/evaluation-jobs//finalize' from empty values."""
    finalize = Mock()
    monkeypatch.setattr(run, "finalize_job", finalize)

    assert run._try_finalize(EvalConfig(bucket="b"), JobOutcome.FAILED, "x")
    assert run._try_finalize(
        EvalConfig(api_host="https://api.example", job_id="1"), JobOutcome.FAILED
    )
    finalize.assert_not_called()


def test_try_finalize_redacts_secrets_from_error(monkeypatch):
    """NCA-EV-007: provider errors can echo the user's key."""
    monkeypatch.setenv("API_KEY", "sk-live-0123456789abcdef")
    finalize = Mock()
    monkeypatch.setattr(run, "finalize_job", finalize)
    config = EvalConfig(api_host="https://api.example", finalize_token="tok", job_id="7")

    run._try_finalize(
        config,
        JobOutcome.FAILED,
        "401 for https://u:pw@h/v1?api-key=sk-live-0123456789abcdef",
        ["a.json"],
    )

    error = finalize.call_args.kwargs["error"]
    assert "sk-live-0123456789abcdef" not in error
    assert "u:pw@" not in error
    assert finalize.call_args.kwargs["failed_pool_files"] == ["a.json"]


def test_setup_logging_routes_src_loggers_and_redacts(monkeypatch, capsys):
    """EV-S-008: INFO from src.* modules reaches stdout, with secrets redacted."""
    monkeypatch.setenv("API_KEY", "secret-key-123456789")
    run._setup_logging()
    run._setup_logging()  # idempotent: one handler only

    import logging

    logging.getLogger("src.adapters.chat.example").info("calling with secret-key-123456789")

    out = capsys.readouterr().out
    assert out.count("calling with") == 1
    assert "src.adapters.chat.example - INFO - calling with [REDACTED]" in out
    assert "secret-key-123456789" not in out


def test_main_exits_with_run_code_and_reports_crash(monkeypatch):
    monkeypatch.setattr(run, "load_dotenv", Mock())
    monkeypatch.setattr(run, "_run", Mock(return_value=3))
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 3

    config = _remote_config()
    monkeypatch.setattr(run, "_run", Mock(side_effect=RuntimeError("boom")))
    monkeypatch.setattr(run.EvalConfig, "from_env", Mock(return_value=config))
    finalize = Mock(return_value=True)
    monkeypatch.setattr(run, "_try_finalize", finalize)
    with pytest.raises(SystemExit) as exc:
        run.main()
    assert exc.value.code == 1
    finalize.assert_called_once_with(
        config, JobOutcome.FAILED, "runner crashed: boom"
    )


def test_ensure_writable_workdir_keeps_writable_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert run.ensure_writable_workdir() == tmp_path
    assert run.Path.cwd() == tmp_path


def test_ensure_writable_workdir_moves_off_read_only_cwd(tmp_path, monkeypatch):
    """P3R-001: Cloud Build's root-owned /workspace vs the non-root runner."""
    read_only = tmp_path / "workspace"
    read_only.mkdir()
    scratch = tmp_path / "scratch"
    monkeypatch.chdir(read_only)
    monkeypatch.setenv("EVAL_WORK_DIR", str(scratch))
    real_access = run.os.access
    monkeypatch.setattr(
        run.os,
        "access",
        lambda path, mode: (
            False if run.Path(path) == read_only else real_access(path, mode)
        ),
    )
    assert run.ensure_writable_workdir() == scratch
    assert run.Path.cwd() == scratch
    assert scratch.is_dir()


def test_ensure_writable_workdir_falls_back_to_temp_dir(tmp_path, monkeypatch):
    read_only = tmp_path / "workspace"
    read_only.mkdir()
    monkeypatch.chdir(read_only)
    monkeypatch.delenv("EVAL_WORK_DIR", raising=False)
    monkeypatch.setattr(run.os, "access", lambda path, mode: False)
    target = run.ensure_writable_workdir()
    assert target != read_only
    assert target.name.startswith("balsam-eval-")
    assert run.Path.cwd() == target
