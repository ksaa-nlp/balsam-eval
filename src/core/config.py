"""Configuration for the evaluation runner.

The runner is launched in two ways:

* Remote (Cloud Build or CodeBuild): the backend sets ``API_HOST``,
  ``FINALIZE_TOKEN``, ``JOB_ID``, ``GCLOUD_BUCKET``, ``RESULTS_PATH`` and
  ``POOL_FILES`` (a comma-separated list of object paths to evaluate), plus
  ``STORAGE_PROVIDER`` (``gcs`` by default, or ``s3``). ``FINALIZE_TOKEN`` is
  a per-job JWT (scope=``finalize``, ~1-week TTL) the runner sends back as a
  Bearer token when calling ``POST /evaluation-jobs/:id/finalize``.
* Local: only ``MODEL`` / ``ADAPTER`` (and optionally ``BASE_URL`` / ``API_KEY``)
  are needed. Input files are the local paths in ``POOL_FILES`` (set by the
  ``balsam-eval FILE...`` CLI) or are discovered from the ``.tasks/``
  directory; result JSONs are written to ``.results/`` and no backend calls
  are made.
"""

import base64
import os
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EvalConfig:
    """Resolved environment for a single runner invocation."""

    base_url: Optional[str] = None
    api_key: Optional[str] = None
    model_name: str = ""
    adapter: str = ""

    # Backend coordinates (remote mode only)
    api_host: Optional[str] = None
    finalize_token: Optional[str] = None
    job_id: Optional[str] = None
    evaluation_id: Optional[str] = None
    benchmark_id: Optional[str] = None
    benchmark_version_id: Optional[str] = None
    category_id: Optional[str] = None

    # Object storage coordinates (remote mode only)
    storage_provider: str = "gcs"
    bucket: Optional[str] = None
    results_path: Optional[str] = None
    media_object_prefix: Optional[str] = None
    pool_files: list[str] = field(default_factory=list)

    # Selection filters / metadata
    evaluation_types: Optional[str] = None
    modalities: Optional[str] = None
    temperature: Optional[str] = None

    # Performance controls
    batch_size: int = 8
    concurrency: int = 8
    bootstrap_iters: int = 100000

    # LLM-as-judge configuration
    llm_judge: list[str] = field(default_factory=list)
    llm_judge_provider: list[str] = field(default_factory=list)
    llm_judge_api_key: list[str] = field(default_factory=list)
    judge_prompt_b64: Optional[str] = None

    @classmethod
    def from_env(cls) -> "EvalConfig":
        """Build a config from process environment variables."""
        return cls(
            base_url=os.getenv("BASE_URL"),
            api_key=os.getenv("API_KEY"),
            model_name=os.getenv("MODEL", ""),
            adapter=os.getenv("ADAPTER", ""),
            api_host=os.getenv("API_HOST"),
            finalize_token=os.getenv("FINALIZE_TOKEN"),
            job_id=os.getenv("JOB_ID"),
            evaluation_id=os.getenv("EVALUATION_ID"),
            benchmark_id=os.getenv("BENCHMARK_ID"),
            benchmark_version_id=os.getenv("BENCHMARK_VERSION_ID"),
            category_id=os.getenv("CATEGORY"),
            storage_provider=(os.getenv("STORAGE_PROVIDER") or "").strip() or "gcs",
            # GCLOUD_BUCKET names the bucket on GCS and S3 alike.
            bucket=os.getenv("GCLOUD_BUCKET"),
            results_path=os.getenv("RESULTS_PATH"),
            media_object_prefix=os.getenv("MEDIA_OBJECT_PREFIX"),
            pool_files=cls._parse_csv_env("POOL_FILES"),
            evaluation_types=os.getenv("EVALUATION_TYPES"),
            modalities=os.getenv("MODALITIES"),
            temperature=os.getenv("TEMPERATURE"),
            batch_size=cls._parse_positive_int_env("EVAL_BATCH_SIZE", 8),
            concurrency=cls._parse_positive_int_env("EVAL_CONCURRENCY", 8),
            bootstrap_iters=cls._parse_non_negative_int_env(
                "EVAL_BOOTSTRAP_ITERS", 100000
            ),
            llm_judge=cls._parse_csv_env("JUDGE_MODEL"),
            llm_judge_provider=cls._parse_csv_env("JUDGE_PROVIDER"),
            llm_judge_api_key=cls._parse_csv_env("JUDGE_API_KEY"),
            judge_prompt_b64=os.getenv("JUDGE_PROMPT_B64"),
        )

    @staticmethod
    def _parse_csv_env(name: str) -> list[str]:
        raw = os.getenv(name, "")
        if not raw:
            return []
        return [v.strip() for v in raw.split(",") if v.strip()]

    @staticmethod
    def _parse_positive_int_env(name: str, default: int) -> int:
        value = EvalConfig._parse_non_negative_int_env(name, default)
        if value < 1:
            raise ValueError(f"{name} must be greater than zero")
        return value

    @staticmethod
    def _parse_non_negative_int_env(name: str, default: int) -> int:
        raw = os.getenv(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = int(raw)
        except ValueError as exc:
            raise ValueError(f"{name} must be an integer") from exc
        if value < 0:
            raise ValueError(f"{name} must not be negative")
        return value

    def is_remote_job(self) -> bool:
        """True when any backend / GCS coordinate has been supplied.

        ``POOL_FILES`` alone does not make a run remote: the CLI
        (``balsam-eval FILE...``) passes local file paths through it.
        """
        return any(
            (
                self.api_host,
                self.finalize_token,
                self.job_id,
                self.bucket,
                self.results_path,
            )
        )

    def validate_local(self) -> None:
        """Ensure the minimum env vars for a local run are set."""
        if not self.model_name:
            raise ValueError("MODEL is required")
        if not self.adapter:
            raise ValueError("ADAPTER is required")

    def validate_remote(self) -> None:
        """Ensure all backend / GCS coordinates required for a remote run are set."""
        required = [
            "api_host",
            "finalize_token",
            "job_id",
            "adapter",
            "model_name",
            "bucket",
            "results_path",
            "media_object_prefix",
        ]
        missing = [attr for attr in required if not getattr(self, attr)]
        if missing:
            raise ValueError(
                "Missing required environment variables for remote run: "
                f"{', '.join(missing)}. Required: API_HOST, FINALIZE_TOKEN, JOB_ID, "
                "ADAPTER, MODEL, GCLOUD_BUCKET, RESULTS_PATH, MEDIA_OBJECT_PREFIX"
            )
        if not self.pool_files:
            raise ValueError("POOL_FILES is required for remote run")
        # Checked here, not in from_env, so main() can still rebuild the config to finalize.
        if self.storage_provider not in ("gcs", "s3"):
            raise ValueError(
                f"STORAGE_PROVIDER must be 'gcs' or 's3', got {self.storage_provider!r}"
            )

    def get_model_args(self, base_url: Optional[str] = None) -> dict[str, Any]:
        """Return the kwargs to pass to the adapter constructor."""
        args: dict[str, Any] = {"model": self.model_name}
        resolved_base_url = base_url or self.base_url
        if resolved_base_url:
            args["base_url"] = resolved_base_url
        if self.api_key:
            args["api_key"] = self.api_key
        if self.concurrency > 1:
            args["num_concurrent"] = self.concurrency
        return args

    def get_judge_prompt(self) -> Optional[str]:
        """Rubric for this job's category, or None when it has none.

        Decoded here, not in ``from_env``, so a bad value is reported as a failed job.
        """
        if not self.judge_prompt_b64:
            return None
        try:
            return base64.b64decode(self.judge_prompt_b64, validate=True).decode("utf-8")
        except ValueError as exc:
            raise ValueError("JUDGE_PROMPT_B64 must contain base64-encoded UTF-8 text") from exc

    def get_evaluation_types_list(self) -> list[str]:
        """Split the comma-separated EVALUATION_TYPES env value into a list."""
        if not self.evaluation_types:
            return []
        return [t.strip() for t in self.evaluation_types.split(",") if t.strip()]
