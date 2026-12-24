"""Backend API client used by the evaluation runner."""

import logging
import hashlib
import time
from enum import Enum
from typing import Any, Dict, Optional

import requests

logger = logging.getLogger(__name__)


class JobOutcome(str, Enum):
    """Terminal outcomes accepted by ``POST /evaluation-jobs/:id/finalize``."""

    SUCCEEDED = "succeeded"
    FAILED = "failed"


def _request_with_retry(
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    json_data: Optional[Dict[str, Any]] = None,
    max_retries: int = 3,
    initial_timeout: float = 30.0,
    max_timeout: float = 120.0,
) -> requests.Response:
    """HTTP request with retry on transient transport and server failures."""
    last_exc: Optional[Exception] = None
    timeout = initial_timeout

    for attempt in range(max_retries):
        try:
            response = requests.request(
                method=method,
                url=url,
                headers=headers,
                json=json_data,
                timeout=timeout,
            )
            if response.status_code not in {429, 500, 502, 503, 504}:
                return response
            last_exc = requests.HTTPError(f"HTTP {response.status_code}")
        except (requests.Timeout, requests.ConnectionError) as e:
            last_exc = e
        if attempt < max_retries - 1:
            wait = min(2 ** attempt, 30)
            timeout = min(timeout * 1.5, max_timeout)
            logger.warning(
                "Request to %s failed (%d/%d); retrying in %ds with timeout=%.1fs",
                url,
                attempt + 1,
                max_retries,
                wait,
                timeout,
            )
            time.sleep(wait)

    raise requests.RequestException(
        f"Failed to call {url} after {max_retries} attempts: {last_exc}"
    ) from last_exc


def finalize_payload(
    *,
    outcome: JobOutcome,
    error: Optional[str] = None,
    failed_pool_files: Optional[list[str]] = None,
    code: Optional[str] = None,
    total_pool_files: Optional[int] = None,
) -> dict[str, Any]:
    """Body of the finalize call; the failure fields are dropped on success."""
    payload: dict[str, Any] = {"outcome": outcome.value}
    if outcome == JobOutcome.FAILED and error:
        payload["error"] = error
    if outcome == JobOutcome.FAILED and failed_pool_files:
        payload["failed_pool_files"] = list(failed_pool_files)
        if total_pool_files:
            payload["total_pool_files"] = total_pool_files
    if outcome == JobOutcome.FAILED and code:
        payload["code"] = code
    return payload


def finalize_job(
    *,
    api_host: str,
    finalize_token: str,
    job_id: str,
    outcome: JobOutcome,
    error: Optional[str] = None,
    failed_pool_files: Optional[list[str]] = None,
    code: Optional[str] = None,
    total_pool_files: Optional[int] = None,
) -> None:
    """Call ``POST {api_host}/evaluation-jobs/{job_id}/finalize`` on the backend.

    Args:
        api_host: Base URL of the backend (no trailing slash).
        finalize_token: Per-job JWT (scope=``finalize``, ~1-week TTL) issued by
            the backend at job-launch time and passed in via the
            ``FINALIZE_TOKEN`` env var. Sent as ``Authorization: Bearer <token>``.
        job_id: Numeric evaluation-job id.
        outcome: Terminal outcome to report.
        error: Optional error message. Only honoured for ``FAILED``.
        failed_pool_files: Pool files (as given in ``POOL_FILES``) that failed.
            Sent only with ``FAILED``; result JSONs of the other files were
            already uploaded to ``RESULTS_PATH``.
        code: Optional stable failure code the UI translates (e.g.
            ``EVALUATION_PARTIAL_POOL_FAILURE``). Sent only with ``FAILED``.
        total_pool_files: Number of pool files the job evaluated. Sent only
            with ``FAILED`` and ``failed_pool_files``.
    """
    payload = finalize_payload(
        outcome=outcome,
        error=error,
        failed_pool_files=failed_pool_files,
        code=code,
        total_pool_files=total_pool_files,
    )

    url = f"{api_host.rstrip('/')}/evaluation-jobs/{job_id}/finalize"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {finalize_token}",
        "Idempotency-Key": hashlib.sha256(
            f"{job_id}:{outcome.value}".encode("utf-8")
        ).hexdigest(),
    }

    response = _request_with_retry("POST", url, headers=headers, json_data=payload)
    if response.status_code >= 400:
        raise RuntimeError(
            f"Finalize call returned HTTP {response.status_code} for job {job_id}: "
            f"{response.text[:500]}"
        )
    logger.info("Finalize OK: job=%s outcome=%s", job_id, outcome.value)
