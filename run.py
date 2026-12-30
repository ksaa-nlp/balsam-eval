"""Unified entry point for evaluation jobs.

The runner evaluates one pool-dataset file at a time. Each file produces a
single result JSON tagged with its category and task.

* **Remote mode** (Cloud Build or CodeBuild): ``POOL_FILES`` lists object paths
  inside ``GCLOUD_BUCKET`` on GCS or S3 (``STORAGE_PROVIDER``). Each file is
  downloaded, evaluated, and the result JSON is uploaded back to
  ``${GCLOUD_BUCKET}/${RESULTS_PATH}/<file>.json``.
  The runner finalises the job by posting to
  ``POST {API_HOST}/evaluation-jobs/{JOB_ID}/finalize``.
* **Local mode**: no backend/GCS coordinates are set. ``POOL_FILES`` (set by
  the ``balsam-eval FILE...`` CLI) lists local files; when it is unset, JSON
  files in ``.tasks/`` are picked up instead. No status calls are made;
  results stay in ``.results/``.

A failing pool file does not stop the job: the remaining files are still
evaluated and their results uploaded, and the job is finalized as failed with
the list of failed files.
"""

import hashlib
import json
import logging
import os
import posixpath
import shutil
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Optional, Tuple

import requests
from dotenv import load_dotenv

from src.core.checkpoint import Checkpoint, use
from src.core.common import (
    configure_ssl_certificates,
    copy_audio_to_temp,
    copy_images_to_temp,
    copy_metrics_combined_to_temp,
    copy_multimodal_utils_to_temp,
    set_api_key_for_adapter,
    setup_directories,
)
from src.core.config import EvalConfig
from src.core.egress import guard_url
from src.core.redaction import SecretRedactionFilter, redact
from src.core.helpers import download_pool_file, leave_report, upload_result_file
from src.db_operations import JobOutcome, finalize_job, finalize_payload
from src.task import LMHDataset

TEMP_DIR = ".temp"
TASKS_DIR = ".tasks"
RESULTS_DIR = ".results"

# Fixed name so log queries match whether started as ``python run.py`` or via the CLI.
logger = logging.getLogger("balsam.run")
logger.setLevel(logging.INFO)

_LOG_FORMAT = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
_NOISY_LOGGERS = ("httpx", "httpcore", "urllib3", "openai", "google", "filelock")


def process_adapter_and_url(
    adapter: str, base_url: Optional[str]
) -> tuple[str, Optional[str]]:
    """Load adapter registrations only once startup progress is visible."""
    from src.adapters.utils import (  # pylint: disable=import-outside-toplevel
        process_adapter_and_url as process,
    )

    return process(adapter, base_url)


def _create_evaluation_job(**kwargs: Any) -> Any:
    """Load lm-eval and metric registrations only when evaluation starts."""
    from src.evaluation import (  # pylint: disable=import-outside-toplevel
        SingleFileEvaluationJob,
    )

    return SingleFileEvaluationJob(**kwargs)


def _create_evaluation_model(
    adapter: str, model_args: dict[str, Any], batch_size: int
) -> Any:
    """Initialize shared evaluator model after startup progress is visible."""
    from src.evaluation import (  # pylint: disable=import-outside-toplevel
        create_evaluation_model,
    )

    return create_evaluation_model(adapter, model_args, batch_size)


def _setup_logging() -> None:
    """Send INFO logs from every module (``src.*`` included) to stdout.

    The handler sits on the root logger so adapter, metric and storage logs
    reach Cloud Build, and it redacts API keys / tokens from every record.
    """
    root = logging.getLogger()
    if not any(getattr(h, "_balsam_handler", False) for h in root.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        handler.addFilter(SecretRedactionFilter())
        setattr(handler, "_balsam_handler", True)
        root.addHandler(handler)
    root.setLevel(logging.INFO)
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def ensure_writable_workdir() -> Path:
    """Move to a writable scratch directory when the current one is read-only.

    Cloud Build starts every step in ``/workspace``, which is owned by root,
    while the runner image runs as an unprivileged user (NCA-EV-005). The
    runner keeps its scratch data (``.temp/``, ``.results/``) relative to the
    working directory, so it switches to ``EVAL_WORK_DIR`` or a private temp
    directory instead of crashing with ``Permission denied: '.temp'``.
    Remote jobs read inputs from GCS, so no relative input path is affected.
    """
    cwd = Path.cwd()
    if os.access(cwd, os.W_OK):
        return cwd
    target = os.environ.get("EVAL_WORK_DIR") or tempfile.mkdtemp(prefix="balsam-eval-")
    Path(target).mkdir(parents=True, exist_ok=True)
    os.chdir(target)
    logger.info("Working directory %s is not writable; using %s", cwd, target)
    return Path(target)


def _log_job_start(config: EvalConfig, sources: list[str]) -> None:
    logger.info("=" * 80)
    logger.info("EVALUATION JOB STARTED")
    logger.info("Timestamp: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("Mode: %s", "remote" if config.is_remote_job() else "local")
    logger.info("Job ID: %s", config.job_id)
    logger.info("Category: %s", config.category_id)
    logger.info("Adapter: %s", config.adapter)
    logger.info("Model: %s", config.model_name)
    logger.info("Files (%d):", len(sources))
    for src in sources:
        logger.info("  - %s", src)
    logger.info("=" * 80)


def _log_job_end(succeeded: bool) -> None:
    logger.info("=" * 80)
    logger.info("EVALUATION JOB %s", "SUCCEEDED" if succeeded else "FAILED")
    logger.info("Timestamp: %s", time.strftime("%Y-%m-%d %H:%M:%S"))
    logger.info("=" * 80)


def resolve_pool_files(config: EvalConfig) -> list[str]:
    """Return the list of source identifiers (GCS paths or local file paths).

    Remote mode: returns POOL_FILES exactly as supplied by the backend.
    Local mode: discovers ``*.json`` task files under ``.tasks/`` (skipping
    already-exported ``_test.json`` / ``_dev.json`` split files).
    """
    if config.pool_files:
        return list(config.pool_files)

    if not os.path.isdir(TASKS_DIR):
        return []

    found: list[str] = []
    for name in sorted(os.listdir(TASKS_DIR)):
        if not name.endswith(".json"):
            continue
        if name.endswith("_test.json") or name.endswith("_dev.json"):
            continue
        found.append(os.path.join(TASKS_DIR, name))
    return found


def _slugify_source(source: str) -> str:
    """Derive a unique filename stem from a pool-file source path.

    The runner can be handed multiple pool files whose basenames collide
    (e.g. ``cat-A/dataset-7.json`` and ``cat-B/dataset-7.json`` after GCS
    prefixing). We hash the full path so each gets a distinct local
    materialisation under ``.temp/`` and a distinct result filename in GCS,
    while still keeping a human-readable suffix.
    """
    stem = Path(source).stem or "pool-file"
    digest = hashlib.sha1(source.encode("utf-8"), usedforsecurity=False).hexdigest()[:8]
    return f"{stem}-{digest}"


def _materialise_pool_file(
    source: str, is_remote: bool, bucket: Optional[str], provider: str = "gcs"
) -> str:
    """Place a pool file into TEMP_DIR in the flat format LMHDataset expects.

    Returns the basename (without extension) of the file inside TEMP_DIR.
    """
    file_stem = _slugify_source(source)
    dest_path = os.path.join(TEMP_DIR, f"{file_stem}.json")

    if is_remote:
        if not bucket:
            raise ValueError("GCLOUD_BUCKET is required for remote pool files")
        download_pool_file(
            bucket=bucket,
            object_path=source,
            dest_path=dest_path,
            provider=provider,
        )
    else:
        os.makedirs(TEMP_DIR, exist_ok=True)
        shutil.copyfile(source, dest_path)

    with open(dest_path, "r", encoding="utf-8") as fp:
        raw = json.load(fp)

    # Legacy local format: payload nested under ``json`` with outer category/task.
    if isinstance(raw, dict) and isinstance(raw.get("json"), dict):
        inner = raw["json"]
        if "task" in raw:
            inner["task"] = raw["task"]
        if "category" in raw:
            inner["category"] = raw["category"]
        normalised: dict[str, Any] = inner
    else:
        normalised = raw

    with open(dest_path, "w", encoding="utf-8") as fp:
        json.dump(normalised, fp, ensure_ascii=False, separators=(",", ":"))

    return Path(dest_path).stem


def _evaluate_one_file(
    *,
    source: str,
    is_remote: bool,
    config: EvalConfig,
    processed_adapter: str,
    model_args: dict[str, Any],
    model: Any = None,
) -> Tuple[str, str]:
    """Evaluate a single pool file. Returns (local_result_path, result_filename)."""
    file_stem = _materialise_pool_file(
        source, is_remote, config.bucket, config.storage_provider
    )

    dataset = LMHDataset(file_stem, directory=TEMP_DIR)
    dataset.custom_prompt = config.get_judge_prompt() or dataset.custom_prompt
    dataset.export()

    # Materialise any referenced media into TEMP_DIR for lm_eval's loader.
    # Remote mode passes the bucket so references stored as object paths
    # (e.g. ``cat-1/dataset-7/img.png``) can be pulled down on demand.
    media_bucket = config.bucket if is_remote else None
    media_object_prefix = (config.media_object_prefix or "") if is_remote else ""
    for split in ("test", "dev"):
        split_file = os.path.join(TEMP_DIR, f"{dataset.file_name}_{split}.json")
        if os.path.exists(split_file):
            copy_images_to_temp(
                split_file,
                TEMP_DIR,
                bucket=media_bucket,
                object_prefix=media_object_prefix,
                provider=config.storage_provider,
            )
            copy_audio_to_temp(
                split_file,
                TEMP_DIR,
                bucket=media_bucket,
                object_prefix=media_object_prefix,
                provider=config.storage_provider,
            )

    category = str(dataset.category_id or config.category_id or "")
    task_id = str(dataset.task_id or "")
    result_filename = f"{file_stem}.json"

    checkpoint = None
    if is_remote and config.bucket and config.results_path:
        # Per evaluation, not per job: resubmitting an evaluation makes a new job, which resumes too.
        evaluation_path = posixpath.dirname(config.results_path.rstrip("/"))
        checkpoint = Checkpoint(
            config.bucket,
            posixpath.join(evaluation_path, "_checkpoint", file_stem),
            config.storage_provider,
        )

    job = _create_evaluation_job(
        task_name=dataset.name,
        category=category,
        task_id=task_id,
        source_pool_path=source,
        adapter=processed_adapter,
        model_args=model_args,
        model=model,
        batch_size=config.batch_size,
        bootstrap_iters=config.bootstrap_iters,
        result_filename=result_filename,
        results_dir=RESULTS_DIR,
    )
    with use(checkpoint):
        return job(), result_filename


def _try_finalize(
    config: EvalConfig,
    outcome: JobOutcome,
    error: Optional[str] = None,
    failed_pool_files: Optional[list[str]] = None,
    code: Optional[str] = None,
    total_pool_files: Optional[int] = None,
) -> bool:
    """Best-effort POST to ``/evaluation-jobs/:id/finalize``.

    Swallows failures so backend availability never determines process status.
    """
    if not config.is_remote_job():
        return True
    api_host = config.api_host or ""
    if not (api_host and config.job_id and config.finalize_token):
        logger.warning(
            "Skipping finalize call: API_HOST, JOB_ID and FINALIZE_TOKEN are all required"
        )
        return True
    if "localhost" in api_host or "127.0.0.1" in api_host:
        logger.info("Skipping finalize call: API_HOST points at localhost (%s)", api_host)
        return True
    if not api_host.lower().startswith("https://"):
        logger.warning("API_HOST is not https; the finalize token is sent in cleartext")
    # Redact before cutting, so a cut can't leave half a key behind.
    safe_error = redact(error)[:4000] if error else None
    try:
        finalize_job(
            api_host=api_host,
            finalize_token=config.finalize_token or "",
            job_id=config.job_id or "",
            outcome=outcome,
            error=safe_error,
            failed_pool_files=failed_pool_files,
            code=code,
            total_pool_files=total_pool_files,
        )
        return True
    except Exception as finalize_exc:  # pylint: disable=broad-exception-caught
        logger.warning("Finalize call failed (%s): %s", outcome.value, finalize_exc)
        leave_report(
            finalize_payload(
                outcome=outcome,
                error=safe_error,
                failed_pool_files=failed_pool_files,
                code=code,
                total_pool_files=total_pool_files,
            )
        )
        return False


def _run() -> int:
    """Execute the job. Returns a process exit code.

    All preparation (config load, validation, dir setup) happens here so
    failures are caught by the top-level handler in ``main`` and reported
    back to the backend via ``finalize``.
    """
    _setup_logging()
    ensure_writable_workdir()
    setup_directories(TEMP_DIR, RESULTS_DIR)
    copy_multimodal_utils_to_temp(TEMP_DIR)
    copy_metrics_combined_to_temp(TEMP_DIR)

    config = EvalConfig.from_env()
    set_api_key_for_adapter(config.adapter, config.api_key)

    is_remote = config.is_remote_job()
    if is_remote:
        config.validate_remote()
        # User-supplied endpoint: refuse metadata/private/loopback targets (SSRF).
        guard_url(config.base_url, what="BASE_URL")
    else:
        config.validate_local()

    pool_files = resolve_pool_files(config)
    _log_job_start(config, pool_files)

    if not pool_files:
        message = "No pool files to evaluate."
        logger.error(message)
        _try_finalize(config, JobOutcome.FAILED, message)
        return 1

    configure_ssl_certificates()
    processed_adapter, processed_base_url = process_adapter_and_url(
        config.adapter, config.base_url
    )
    model_args = config.get_model_args(processed_base_url)
    model = _create_evaluation_model(
        processed_adapter, model_args, config.batch_size
    )

    failures: list[tuple[str, str]] = []
    for source in pool_files:
        logger.info("--- Evaluating: %s ---", source)
        try:
            local_result, result_filename = _evaluate_one_file(
                source=source,
                is_remote=is_remote,
                config=config,
                processed_adapter=processed_adapter,
                model_args=model_args,
                model=model,
            )
            if is_remote and config.bucket and config.results_path:
                upload_result_file(
                    bucket=config.bucket,
                    local_path=local_result,
                    object_path=f"{config.results_path.rstrip('/')}/{result_filename}",
                    provider=config.storage_provider,
                )
            logger.info("Completed: %s", source)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Keep going: one bad dataset must not discard the files that score.
            error = _error_text(exc)
            logger.error("Failed to evaluate %s: %s", source, error)
            logger.error("Traceback:\n%s", traceback.format_exc())
            failures.append((source, error))

    if failures:
        _log_job_end(False)
        _try_finalize(
            config,
            JobOutcome.FAILED,
            _failure_message(failures, len(pool_files)),
            [source for source, _ in failures],
            # A stable code + counts so the UI can show a translated message.
            code=PARTIAL_POOL_FAILURE_CODE if len(pool_files) > 1 else None,
            total_pool_files=len(pool_files),
        )
        return 1

    _log_job_end(True)
    _try_finalize(config, JobOutcome.SUCCEEDED)
    return 0


PARTIAL_POOL_FAILURE_CODE = "EVALUATION_PARTIAL_POOL_FAILURE"


def _error_text(exc: BaseException) -> str:
    """The error plus the provider's own answer, which adapters keep only as its cause."""
    cause = exc
    while cause.__cause__:
        cause = cause.__cause__
    details = [str(cause)]
    if isinstance(cause, requests.HTTPError) and cause.response is not None:
        details.append(cause.response.text[:500])
    text = str(exc)
    for detail in details:
        if detail not in text:
            text += f": {detail}"
    return text


def _failure_message(failures: list[tuple[str, str]], total: int) -> str:
    """Summarise failed pool files by basename (no internal bucket paths)."""
    parts = [f"{os.path.basename(source) or source}: {error}" for source, error in failures]
    if len(failures) == 1 and total == 1:
        return parts[0]
    return f"{len(failures)} of {total} pool files failed. " + "; ".join(parts)


def main() -> None:
    """Top-level entry point.

    A bare ``try/except`` here is what stops the backend from sitting on a
    stuck job: any unexpected exception (config validation failure, GCS auth
    error, import-time crash, etc.) is reported via ``finalize`` instead of
    letting the runner exit silently.
    """
    try:
        load_dotenv(Path.cwd() / ".env")
        exit_code = _run()
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Fatal error in runner: %s", exc)
        logger.error("Traceback:\n%s", traceback.format_exc())
        # Best-effort: rebuild minimum config from env to report the failure.
        try:
            config = EvalConfig.from_env()
            _try_finalize(config, JobOutcome.FAILED, f"runner crashed: {exc}")
        except Exception as cfg_exc:  # pylint: disable=broad-exception-caught
            logger.error("Could not load config to report crash: %s", cfg_exc)
        sys.exit(1)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
