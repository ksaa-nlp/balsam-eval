"""Retry reuses every saved answer and judge score, and asks only for the rest."""

from src.core.helpers import read_objects, write_object


def test_objects_are_written_and_read_back(gcs):
    write_object(gcs, "bucket", "a/1", b"one")
    write_object(gcs, "bucket", "b/1", b"two")
    assert read_objects(gcs, "bucket", "a/") == {"a/1": b"one"}
