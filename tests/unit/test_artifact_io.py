"""Tests for the shared deterministic artifact I/O contract."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.services.artifact_io import (
    atomic_write_bytes,
    atomic_write_json,
    atomic_write_jsonl,
    canonical_json_bytes,
    canonical_jsonl_bytes,
    read_jsonl,
    sha256_file,
)


class _Row(BaseModel):
    label: str
    value: int


def test_canonical_json_bytes_are_stable_and_unicode_safe() -> None:
    assert canonical_json_bytes({"z": "聚氨酯", "a": 1}) == (
        '{\n  "a": 1,\n  "z": "聚氨酯"\n}\n'.encode()
    )


def test_jsonl_supports_models_and_preserves_rendering_modes() -> None:
    rows = [_Row(label="A", value=1)]
    assert canonical_jsonl_bytes(rows) == b'{"label": "A", "value": 1}\n'
    assert canonical_jsonl_bytes(rows, compact=True) == b'{"label":"A","value":1}\n'


def test_atomic_writers_replace_complete_files(tmp_path: Path) -> None:
    binary_path = tmp_path / "nested" / "artifact.bin"
    atomic_write_bytes(binary_path, b"first")
    atomic_write_bytes(binary_path, b"second")
    assert binary_path.read_bytes() == b"second"

    json_path = tmp_path / "artifact.json"
    atomic_write_json(json_path, {"value": "完整"})
    assert json_path.read_bytes() == canonical_json_bytes({"value": "完整"})

    jsonl_path = tmp_path / "artifact.jsonl"
    atomic_write_jsonl(jsonl_path, [{"value": 1}], compact=True)
    assert read_jsonl(jsonl_path) == [{"value": 1}]


def test_atomic_writer_cleans_temporary_file_on_replace_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "artifact.json"

    def _fail_replace(source: Path, destination: Path) -> None:
        raise OSError(f"cannot replace {source} with {destination}")

    monkeypatch.setattr("backend.services.artifact_io.os.replace", _fail_replace)
    with pytest.raises(OSError, match="cannot replace"):
        atomic_write_json(target, {"value": 1})

    assert not target.exists()
    assert list(tmp_path.iterdir()) == []


def test_sha256_file_hashes_exact_bytes(tmp_path: Path) -> None:
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"artifact")
    assert sha256_file(path) == (
        "c7c5c1d70c5dec4416ab6158afd0b223ef40c29b1dc1f97ed9428b94d4cadb1c"
    )


def test_read_jsonl_can_accept_missing_optional_sidecar(tmp_path: Path) -> None:
    path = tmp_path / "missing.jsonl"
    assert read_jsonl(path, missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(path)
