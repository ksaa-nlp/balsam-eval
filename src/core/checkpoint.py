"""Model answers and judge replies saved as they arrive, so Retry never asks for them again."""

import hashlib
import json
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from typing import Any, Optional

from tqdm import tqdm

from src.core.helpers import read_objects, storage_client, write_object

logger = logging.getLogger(__name__)

# A wrong key or a provider outage fails every question alike, so the file stops early.
MAX_FAILURES_IN_A_ROW = 5


def fingerprint(*parts: Any) -> str:
    """Hash of everything that decides a reply; a changed setting gives another name."""
    digest = hashlib.sha256()
    for part in parts:
        data = (
            part
            if isinstance(part, bytes)
            else json.dumps(part, sort_keys=True, default=str).encode()
        )
        digest.update(len(data).to_bytes(8, "big"))
        digest.update(data)
    return digest.hexdigest()


class Checkpoint:
    """Everything saved for one pool file, one storage object per reply."""

    def __init__(self, bucket: str, prefix: str, provider: str = "gcs"):
        self._bucket = bucket
        self._prefix = f"{prefix.rstrip('/')}/"
        self._provider = provider
        self._client = storage_client(provider)
        # A failed read raises: starting without the saved replies would ask everything again.
        self._saved: dict[str, Any] = {
            path.removeprefix(self._prefix): json.loads(data)
            for path, data in read_objects(
                self._client, provider, bucket, self._prefix
            ).items()
        }

    def get(self, name: str) -> Any:
        """The saved reply, or None."""
        return self._saved.get(name)

    def save(self, name: str, reply: Any) -> None:
        """Store a reply. A failed write only costs asking again, so it never fails the run."""
        self._saved[name] = reply
        try:
            # The backend zips every ``.json`` under the evaluation, so names carry no extension.
            write_object(
                self._client,
                self._provider,
                self._bucket,
                f"{self._prefix}{name}",
                json.dumps(reply).encode(),
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("Could not save a reply; a retry will ask for it again: %s", exc)


_ACTIVE: Optional[Checkpoint] = None


def active() -> Optional[Checkpoint]:
    """The checkpoint of the pool file being evaluated; None in a local run."""
    return _ACTIVE


@contextmanager
def use(checkpoint: Optional[Checkpoint]) -> Iterator[None]:
    """Make ``checkpoint`` the active one: lm-eval gives metrics no way to receive it."""
    global _ACTIVE  # pylint: disable=global-statement
    previous, _ACTIVE = _ACTIVE, checkpoint
    try:
        yield
    finally:
        _ACTIVE = previous


def run_all(
    work: Callable[[Any], None], items: Sequence[Any], *, desc: str, workers: int = 1
) -> None:
    """Run ``work`` on every item, raising only once the others are done and saved.

    Without an active checkpoint nothing would be kept, so the first failure stops the run.
    """
    limit = MAX_FAILURES_IN_A_ROW if active() else 1
    lock = threading.Lock()
    failures: list[Exception] = []
    done = in_a_row = 0
    stopped = False

    def attempt(item: Any) -> None:
        nonlocal done, in_a_row, stopped
        if stopped:
            return
        try:
            work(item)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.error("%s: one item failed: %s", desc, exc)
            with lock:
                failures.append(exc)
                in_a_row += 1
                stopped = stopped or in_a_row >= limit
        else:
            with lock:
                done += 1
                in_a_row = 0

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in tqdm(
            pool.map(attempt, items), total=len(items), desc=desc, disable=not items
        ):
            pass

    if not failures:
        return
    if limit == 1:
        raise failures[0]
    summary = f"{len(failures)} of {len(items)} failed, {done} saved for the next retry"
    if stopped:
        not_tried = len(items) - done - len(failures)
        summary += f", {not_tried} not tried after {limit} failures in a row"
    raise RuntimeError(f"{failures[0]} ({summary})") from failures[0]
