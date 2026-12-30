"""Retry reuses every saved answer and judge score, and asks only for the rest."""

import threading

import pytest

from src.core import checkpoint as checkpoint_module
from src.core.checkpoint import Checkpoint, run_all
from src.core.helpers import read_objects, write_object

PREFIX = "dev/evaluations/7/_checkpoint/pool-1"


# --- carrying on --------------------------------------------------------------


def run_failing(monkeypatch, failing, total=20, workers=1, saving=True):
    monkeypatch.setattr(checkpoint_module, "_ACTIVE", object() if saving else None)
    tried = []

    def work(item):
        tried.append(item)
        if item in failing:
            raise ValueError(f"bad {item}")

    with pytest.raises(Exception) as raised:
        run_all(work, range(total), desc="work", workers=workers)
    return tried, raised.value


def test_scattered_failures_do_not_stop_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, {0, 1, 2, 3, 5, 6, 7, 8, 19})
    assert tried == list(range(20))
    assert str(error) == "bad 0 (9 of 20 failed, 11 saved for the next retry)"


def test_five_failures_in_a_row_stop_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, set(range(2, 20)))
    assert tried == list(range(7))
    assert str(error) == (
        "bad 2 (5 of 20 failed, 2 saved for the next retry, "
        "13 not tried after 5 failures in a row)"
    )


def test_without_a_checkpoint_the_first_failure_stops_the_run(monkeypatch):
    tried, error = run_failing(monkeypatch, {3}, saving=False)
    assert tried == [0, 1, 2, 3]
    assert isinstance(error, ValueError)


def test_calls_in_flight_finish_after_the_run_stops(monkeypatch):
    monkeypatch.setattr(checkpoint_module, "_ACTIVE", object())
    stopped = threading.Event()
    finished = []

    def work(item):
        if item == 0:
            assert stopped.wait(5)
            finished.append(item)
            return
        if item == 5:
            stopped.set()
        raise ValueError("outage")

    with pytest.raises(RuntimeError, match="outage"):
        run_all(work, range(50), desc="work", workers=2)
    assert finished == [0]


# --- storage ------------------------------------------------------------------


# --- storage ------------------------------------------------------------------


def test_another_pool_file_with_a_longer_name_is_not_loaded(gcs):
    gcs.objects[f"{PREFIX}2/name"] = b'"other"'
    assert Checkpoint("bucket", PREFIX).get("name") is None


def test_replies_keep_arabic_and_broken_surrogates(gcs):
    reply = "إجابة \ud800"
    Checkpoint("bucket", PREFIX).save("name", reply)
    assert Checkpoint("bucket", PREFIX).get("name") == reply


def test_objects_are_written_and_read_back(gcs):
    write_object(gcs, "bucket", "a/1", b"one")
    write_object(gcs, "bucket", "b/1", b"two")
    assert read_objects(gcs, "bucket", "a/") == {"a/1": b"one"}
