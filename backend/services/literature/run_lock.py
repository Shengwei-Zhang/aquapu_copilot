"""Atomic per-document run locks with stale-process recovery."""

from __future__ import annotations

import json
import os
from contextlib import AbstractContextManager
from datetime import UTC, datetime
from pathlib import Path


class RunAlreadyActiveError(RuntimeError):
    """Raised when a non-stale per-document lock already exists."""


class RunLock(AbstractContextManager["RunLock"]):
    """Atomic per-document lock with stale-process recovery."""

    def __init__(
        self,
        path: Path,
        run_id: str,
        *,
        stale_after_seconds: int = 3600,
    ) -> None:
        self.path = path
        self.run_id = run_id
        self.stale_after_seconds = stale_after_seconds
        self.acquired = False

    def __enter__(self) -> RunLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not self._recoverable():
            raise RunAlreadyActiveError(f"Document run already active: {self.path}")
        if self.path.exists():
            self.path.unlink()
        payload = {
            "run_id": self.run_id,
            "pid": os.getpid(),
            "created_at": datetime.now(UTC).isoformat(),
        }
        try:
            descriptor = os.open(
                self.path,
                os.O_CREAT | os.O_EXCL | os.O_WRONLY,
                0o600,
            )
        except FileExistsError as exc:
            raise RunAlreadyActiveError(f"Document run already active: {self.path}") from exc
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle)
        self.acquired = True
        return self

    def __exit__(self, *args: object) -> None:
        if self.acquired:
            self.path.unlink(missing_ok=True)
            self.acquired = False

    def is_recoverable(self) -> bool:
        """Return whether an existing lock is provably stale.

        This read-only probe is used by API job recovery. It never removes the
        lock; the stage runner performs the atomic replacement when it starts.
        """

        return self.path.exists() and self._recoverable()

    def _recoverable(self) -> bool:
        age = datetime.now(UTC).timestamp() - self.path.stat().st_mtime
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            pid = int(payload["pid"])
        except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
            return age > self.stale_after_seconds
        if pid == os.getpid():
            return False
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        # A live process owns the document regardless of lock age. Long thesis
        # runs routinely exceed the stale-age threshold.
        return False
