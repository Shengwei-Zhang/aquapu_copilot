"""Shared deterministic I/O primitives for versioned pipeline artifacts.

The literature pipeline writes hash-bound JSON and JSONL files in many stages.
Keeping byte rendering and atomic replacement here prevents each stage from
silently developing a different serialization or durability contract.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast


def sha256_file(path: Path) -> str:
    """Return the SHA-256 digest of a file's exact bytes."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical_json_bytes(payload: Any) -> bytes:
    """Render the canonical, human-readable JSON artifact representation."""

    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def canonical_jsonl_bytes(
    rows: Iterable[Any],
    *,
    compact: bool = False,
) -> bytes:
    """Render deterministic JSONL while accepting dicts or Pydantic models."""

    separators = (",", ":") if compact else None
    rendered: list[str] = []
    for row in rows:
        model_dump = getattr(row, "model_dump", None)
        value = model_dump(mode="json") if callable(model_dump) else row
        rendered.append(
            json.dumps(
                value,
                ensure_ascii=False,
                sort_keys=True,
                separators=separators,
            )
            + "\n"
        )
    return "".join(rendered).encode("utf-8")


def atomic_write_bytes(path: Path, content: bytes) -> None:
    """Durably replace a file after writing complete content beside the target."""

    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    """Atomically write canonical JSON."""

    atomic_write_bytes(path, canonical_json_bytes(payload))


def atomic_write_jsonl(
    path: Path,
    rows: Iterable[Any],
    *,
    compact: bool = False,
) -> None:
    """Atomically write deterministic JSONL."""

    atomic_write_bytes(path, canonical_jsonl_bytes(rows, compact=compact))


def read_jsonl(path: Path, *, missing_ok: bool = False) -> list[dict[str, Any]]:
    """Read JSON objects from JSONL without mutating or interpreting values."""

    if missing_ok and not path.is_file():
        return []
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
