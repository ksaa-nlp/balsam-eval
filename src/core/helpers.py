"""Helper utilities for dataset normalisation and object storage IO (GCS or S3)."""

import logging
import os
import unicodedata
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
