"""Helper utilities for dataset normalisation and object storage IO (GCS or S3)."""

import json
import logging
import os
import tempfile
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import boto3
from google.cloud import storage  # type: ignore[attr-defined]

logger = logging.getLogger(__name__)


def normalize_string(text: str) -> str:
    """Normalise a string for use as an ID or filename."""
    return (
        unicodedata.normalize("NFKC", text)
        .lower()
        .replace("\x00", "")
        .strip()[:255]
        .replace(" ", "_")
        .replace(".", "_")
        .replace("/", "_")
    )


def sanitize_config_name(name: str) -> str:
    """Strip characters forbidden by the HuggingFace ``datasets`` library."""
    forbidden = "<>:/\\|?*"
    sanitized = name
    for char in forbidden:
        sanitized = sanitized.replace(char, "_")
    return sanitized


def storage_client(provider: str) -> Any:
    """Return an S3 or GCS client built from the platform's default credentials."""
    return boto3.client("s3") if provider == "s3" else storage.Client()


def object_uri(provider: str, bucket: str, object_path: str) -> str:
    """Format ``bucket/object_path`` as an ``s3://`` or ``gs://`` URI for logs."""
    return f"{'s3' if provider == 's3' else 'gs'}://{bucket}/{object_path}"


def download_object(
    client: Any,
    provider: str,
    bucket: str,
    object_path: str,
    dest_path: str,
) -> None:
    """Download one object with a client from :func:`storage_client`."""
    if provider == "s3":
        client.download_file(bucket, object_path, dest_path)
    else:
        client.bucket(bucket).blob(object_path).download_to_filename(dest_path)


def download_pool_file(
    bucket: str,
    object_path: str,
    dest_path: str,
    provider: str = "gcs",
) -> None:
    """Download a single object to ``dest_path``.

    Args:
        bucket: Bucket name.
        object_path: Object path within the bucket.
        dest_path: Local file path to write to (parent dirs are created).
        provider: ``gcs`` or ``s3``.
    """
    parent = os.path.dirname(dest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    download_object(storage_client(provider), provider, bucket, object_path, dest_path)
    logger.info(
        "Downloaded %s -> %s", object_uri(provider, bucket, object_path), dest_path
    )


def write_object(
    client: Any, provider: str, bucket: str, object_path: str, data: bytes
) -> None:
    """Write one object with a client from :func:`storage_client`."""
    if provider == "s3":
        client.put_object(Bucket=bucket, Key=object_path, Body=data)
    else:
        client.bucket(bucket).blob(object_path).upload_from_string(data)


def read_objects(
    client: Any, provider: str, bucket: str, prefix: str
) -> dict[str, bytes]:
    """Read every object under ``prefix``, keyed by its full path."""
    if provider == "s3":
        pages = client.get_paginator("list_objects_v2").paginate(
            Bucket=bucket, Prefix=prefix
        )
        paths = [item["Key"] for page in pages for item in page.get("Contents", [])]
    else:
        paths = [blob.name for blob in client.list_blobs(bucket, prefix=prefix)]

    def read(path: str) -> bytes:
        if provider == "s3":
            data: bytes = client.get_object(Bucket=bucket, Key=path)["Body"].read()
        else:
            data = client.bucket(bucket).blob(path).download_as_bytes()
        return data

    with ThreadPoolExecutor(max_workers=8) as pool:
        return dict(zip(paths, pool.map(read, paths)))


def leave_report(payload: dict[str, Any]) -> None:
    """Best-effort: keep a report the backend didn't take where its reconcile pass looks for it.

    A backend with a private address can't be called from a build, but it can read the bucket.
    """
    bucket, path, build_id = (
        os.getenv(name, "").strip() for name in ("REPORTS_BUCKET", "REPORTS_PATH", "BUILD_ID")
    )
    if not (bucket and path and build_id):
        return
    try:
        with tempfile.TemporaryDirectory() as directory:
            local_path = os.path.join(directory, "report.json")
            with open(local_path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)
            upload_result_file(
                bucket, local_path, f"{path}/{build_id}", os.getenv("STORAGE_PROVIDER") or "gcs"
            )
    except Exception as exc:  # pylint: disable=broad-exception-caught
        logger.error("Could not leave the undelivered report in storage: %s", exc)


def upload_result_file(
    bucket: str,
    local_path: str,
    object_path: str,
    provider: str = "gcs",
) -> None:
    """Upload a local JSON result file to ``bucket/object_path``."""
    content_type = "application/json; charset=utf-8"
    client = storage_client(provider)
    if provider == "s3":
        client.upload_file(
            local_path, bucket, object_path, ExtraArgs={"ContentType": content_type}
        )
    else:
        client.bucket(bucket).blob(object_path).upload_from_filename(
            local_path, content_type=content_type
        )
    logger.info(
        "Uploaded %s -> %s", local_path, object_uri(provider, bucket, object_path)
    )
