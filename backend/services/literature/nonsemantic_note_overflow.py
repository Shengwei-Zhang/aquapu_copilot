"""Deterministic salvage for non-semantic completeness-audit note overflow."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Callable
from typing import Any

from backend.domain.literature_stage3a import CompletenessAuditResponse
from backend.services.literature.stage3a_pipeline import _canonical_json_hash

POLICY_VERSION = "nonsemantic-note-overflow-policy-v1"
OMISSION_MARKER = "…[truncated]"


class NoteOverflowSalvageError(ValueError):
    """Raised when a response is not eligible for note-only salvage."""


def normalization_cache_key(
    *,
    original_cache_key: str,
    policy_version: str,
    validator_version: str,
) -> str:
    return hashlib.sha256(
        json.dumps(
            {
                "original_cache_key": original_cache_key,
                "normalization_policy": policy_version,
                "validator_version": validator_version,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def truncate_unicode_note(
    note: str,
    *,
    maximum_length: int,
    omission_marker: str = OMISSION_MARKER,
) -> str:
    """Keep a Unicode-safe prefix and count the marker within the limit."""

    if len(note) <= maximum_length:
        return note
    if maximum_length < len(omission_marker):
        raise NoteOverflowSalvageError("note limit is smaller than omission marker")
    return note[: maximum_length - len(omission_marker)] + omission_marker


def _strict_response_shape(payload: Any) -> None:
    if not isinstance(payload, dict):
        raise NoteOverflowSalvageError("raw response must be one JSON object")
    if set(payload) != {"misses", "notes"}:
        raise NoteOverflowSalvageError("response has missing or unknown top-level fields")
    if not isinstance(payload["misses"], list) or not isinstance(payload["notes"], list):
        raise NoteOverflowSalvageError("misses and notes must be arrays")
    allowed_miss_fields = {
        "evidence_ids",
        "context_pack_id",
        "table_id",
        "row_index",
        "note",
    }
    for index, miss in enumerate(payload["misses"]):
        if not isinstance(miss, dict) or set(miss) - allowed_miss_fields:
            raise NoteOverflowSalvageError(
                f"misses[{index}] has unknown or invalid fields"
            )
        if "note" not in miss or not isinstance(miss["note"], str):
            raise NoteOverflowSalvageError(f"misses[{index}].note is required")
    if any(not isinstance(note, str) for note in payload["notes"]):
        raise NoteOverflowSalvageError("all top-level notes must be strings")


def _semantic_view(payload: dict[str, Any]) -> dict[str, Any]:
    semantic = copy.deepcopy(payload)
    semantic.pop("notes", None)
    for miss in semantic.get("misses") or []:
        if isinstance(miss, dict):
            miss.pop("note", None)
    return semantic


def salvage_nonsemantic_note_overflow(
    *,
    raw_content: str,
    unit_id: str,
    expected_unit_id: str,
    original_cache_key: str,
    validator_version: str,
    note_limit: int,
    provider_provenance: list[dict[str, Any]],
    semantic_validator: Callable[[CompletenessAuditResponse], None],
) -> tuple[CompletenessAuditResponse, dict[str, Any]]:
    """Validate and truncate notes only, preserving raw content for audit."""

    if unit_id != expected_unit_id:
        raise NoteOverflowSalvageError("unit ID changed")
    if not isinstance(raw_content, str) or not raw_content.strip():
        raise NoteOverflowSalvageError("raw provider content is unavailable")
    try:
        raw_payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        raise NoteOverflowSalvageError("raw provider content is not complete JSON") from exc
    _strict_response_shape(raw_payload)
    try:
        raw_response = CompletenessAuditResponse.model_validate(raw_payload)
        semantic_validator(raw_response)
    except Exception as exc:
        raise NoteOverflowSalvageError(
            "response has a non-note schema, evidence, or semantic error"
        ) from exc

    overflow_rows: list[dict[str, Any]] = []
    canonical_payload = copy.deepcopy(raw_payload)
    for index, miss in enumerate(raw_payload["misses"]):
        note = miss["note"]
        if len(note) <= note_limit:
            continue
        canonical = truncate_unicode_note(note, maximum_length=note_limit)
        canonical_payload["misses"][index]["note"] = canonical
        overflow_rows.append(
            {
                "json_path": f"$.misses[{index}].note",
                "raw_note": note,
                "raw_note_sha256": hashlib.sha256(note.encode()).hexdigest(),
                "raw_note_length": len(note),
                "schema_limit": note_limit,
                "canonical_note_length": len(canonical),
            }
        )
    for index, note in enumerate(raw_payload["notes"]):
        if len(note) <= note_limit:
            continue
        canonical = truncate_unicode_note(note, maximum_length=note_limit)
        canonical_payload["notes"][index] = canonical
        overflow_rows.append(
            {
                "json_path": f"$.notes[{index}]",
                "raw_note": note,
                "raw_note_sha256": hashlib.sha256(note.encode()).hexdigest(),
                "raw_note_length": len(note),
                "schema_limit": note_limit,
                "canonical_note_length": len(canonical),
            }
        )
    if not overflow_rows:
        raise NoteOverflowSalvageError("note overflow is not the sole validation error")
    if _semantic_view(raw_payload) != _semantic_view(canonical_payload):
        raise NoteOverflowSalvageError("normalization changed semantic fields")
    canonical_response = CompletenessAuditResponse.model_validate(canonical_payload)
    semantic_validator(canonical_response)
    if any(
        len(miss.note) > note_limit for miss in canonical_response.misses
    ) or any(len(note) > note_limit for note in canonical_response.notes):
        raise NoteOverflowSalvageError("canonical note still exceeds schema limit")

    raw_response_sha = hashlib.sha256(raw_content.encode()).hexdigest()
    canonical_response_payload = canonical_response.model_dump(mode="json")
    artifact = {
        "version": "nonsemantic-note-overflow-normalization-artifact-v1",
        "normalization_policy": POLICY_VERSION,
        "validator_version": validator_version,
        "unit_id": unit_id,
        "original_cache_key": original_cache_key,
        "normalization_cache_key": normalization_cache_key(
            original_cache_key=original_cache_key,
            policy_version=POLICY_VERSION,
            validator_version=validator_version,
        ),
        "note_overflow": True,
        "raw_provider_response": raw_content,
        "raw_response_sha256": raw_response_sha,
        "canonical_response": canonical_response_payload,
        "canonical_response_sha256": _canonical_json_hash(
            canonical_response_payload
        ),
        "overflows": overflow_rows,
        "provider_provenance": provider_provenance,
        "semantic_fields_changed": False,
        "provider_calls": 0,
    }
    return canonical_response, artifact
