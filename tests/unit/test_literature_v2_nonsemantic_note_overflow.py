"""Non-semantic completeness-note normalization tests."""

from __future__ import annotations

import hashlib
import json

import pytest

from backend.domain.literature_stage3a import CompletenessAuditResponse
from backend.services.literature.nonsemantic_note_overflow import (
    POLICY_VERSION,
    NoteOverflowSalvageError,
    normalization_cache_key,
    salvage_nonsemantic_note_overflow,
)

NOTE_LIMIT = 64


def _raw(*, note: str | None = None, extra: dict[str, object] | None = None) -> str:
    payload: dict[str, object] = {
        "misses": [
            {
                "evidence_ids": ["EVD-1"],
                "context_pack_id": "CTX-1",
                "table_id": "TBL-1",
                "row_index": 2,
                "note": note or ("证据说明" * 30),
            }
        ],
        "notes": [],
    }
    payload.update(extra or {})
    return json.dumps(payload, ensure_ascii=False)


def _validator(response: CompletenessAuditResponse) -> None:
    miss = response.misses[0]
    assert miss.evidence_ids == ["EVD-1"]
    assert miss.context_pack_id == "CTX-1"
    assert miss.table_id == "TBL-1"
    assert miss.row_index == 2


def _salvage(raw_content: str) -> tuple[CompletenessAuditResponse, dict[str, object]]:
    return salvage_nonsemantic_note_overflow(
        raw_content=raw_content,
        unit_id="UNIT-1",
        expected_unit_id="UNIT-1",
        original_cache_key="cache",
        validator_version="validator-v1",
        note_limit=NOTE_LIMIT,
        provider_provenance=[{"provider": "deepseek", "request_hash": "request"}],
        semantic_validator=_validator,
    )


def test_only_note_overflow_is_salvaged_and_raw_note_is_preserved() -> None:
    raw = _raw()
    canonical, artifact = _salvage(raw)
    overflow = artifact["overflows"][0]

    assert len(canonical.misses[0].note) == NOTE_LIMIT
    assert canonical.misses[0].note.endswith("…[truncated]")
    assert artifact["raw_provider_response"] == raw
    assert artifact["raw_response_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    assert overflow["raw_note_sha256"] == hashlib.sha256(
        ("证据说明" * 30).encode()
    ).hexdigest()
    assert overflow["raw_note"] == "证据说明" * 30
    assert artifact["semantic_fields_changed"] is False
    assert artifact["provider_calls"] == 0


def test_canonical_note_and_artifact_are_deterministic() -> None:
    first_response, first = _salvage(_raw())
    second_response, second = _salvage(_raw())
    third_response, third = _salvage(_raw())
    assert first_response == second_response == third_response
    assert first == second == third


def test_semantic_fields_are_byte_equivalent_before_and_after() -> None:
    raw = json.loads(_raw())
    canonical, _ = _salvage(json.dumps(raw, ensure_ascii=False))
    miss = canonical.model_dump(mode="json")["misses"][0]
    raw_miss = raw["misses"][0]
    for field in (
        "evidence_ids",
        "context_pack_id",
        "table_id",
        "row_index",
    ):
        assert miss[field] == raw_miss[field]


def test_unknown_or_other_field_cannot_be_salvaged() -> None:
    with pytest.raises(NoteOverflowSalvageError, match="unknown"):
        _salvage(_raw(extra={"reason": "X" * 100}))


def test_multiple_schema_errors_cannot_be_salvaged() -> None:
    payload = json.loads(_raw())
    payload["misses"][0]["evidence_ids"] = "not-a-list"
    with pytest.raises(NoteOverflowSalvageError, match="non-note"):
        _salvage(json.dumps(payload, ensure_ascii=False))


def test_missing_raw_content_cannot_be_salvaged() -> None:
    with pytest.raises(NoteOverflowSalvageError, match="unavailable"):
        _salvage("")


def test_policy_or_validator_change_invalidates_normalization_cache() -> None:
    baseline = normalization_cache_key(
        original_cache_key="cache",
        policy_version=POLICY_VERSION,
        validator_version="validator-v1",
    )
    changed_policy = normalization_cache_key(
        original_cache_key="cache",
        policy_version="nonsemantic-note-overflow-policy-v2",
        validator_version="validator-v1",
    )
    changed_validator = normalization_cache_key(
        original_cache_key="cache",
        policy_version=POLICY_VERSION,
        validator_version="validator-v2",
    )
    assert len({baseline, changed_policy, changed_validator}) == 3
