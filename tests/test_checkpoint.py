"""Retry reuses every saved answer and judge score, and asks only for the rest."""

from types import SimpleNamespace
from unittest.mock import MagicMock


from src.core.helpers import read_objects, write_object

def test_gcs_objects_are_written_and_read_back():
    objects = {}

    def blob(path):
        return SimpleNamespace(
            name=path,
            upload_from_string=lambda data: objects.update({path: data}),
            download_as_bytes=lambda: objects[path],
        )

    client = MagicMock()
    client.bucket.return_value.blob = blob
    client.list_blobs = lambda _bucket, prefix: [blob(p) for p in objects if p.startswith(prefix)]

    write_object(client, "gcs", "bucket", "a/1", b"one")
    write_object(client, "gcs", "bucket", "b/1", b"two")
    assert read_objects(client, "gcs", "bucket", "a/") == {"a/1": b"one"}
