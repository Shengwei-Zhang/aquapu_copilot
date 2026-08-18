"""Local JSON salvage used by routed executor parse/repair."""

from __future__ import annotations

import json

import pytest

from backend.llm.routing.executor import local_json_repair


def test_local_json_repair_strips_fence_and_trailing_comma() -> None:
    raw = '```json\n{"a": 1, "b": [1, 2,],}\n```'
    assert json.loads(local_json_repair(raw)) == {"a": 1, "b": [1, 2]}


def test_local_json_repair_salvages_truncated_object() -> None:
    raw = '{"document_id": "DOC", "samples": [{"local_ref": "SAMP-1", "note": "x"'
    repaired = local_json_repair(raw)
    payload = json.loads(repaired)
    assert payload["document_id"] == "DOC"
    assert isinstance(payload["samples"], list)


def test_local_json_repair_rejects_empty() -> None:
    with pytest.raises(json.JSONDecodeError):
        local_json_repair("   ")
