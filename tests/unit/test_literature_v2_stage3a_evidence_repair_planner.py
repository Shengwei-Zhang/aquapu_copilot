from __future__ import annotations

import copy

import pytest

from backend.services.literature.stage3a_evidence_repair_planner import (
    EvidenceRepairDecision,
    EvidenceRepairPlanningError,
    EvidenceRepairResponse,
    RepairPayloadField,
    _canonical_bytes,
    _deterministic_rows,
    validate_repair_response,
)


def _matrix_row(
    *,
    evidence_id: str,
    disposition: str,
    deterministic: bool = True,
) -> dict[str, object]:
    return {
        "evidence_id": evidence_id,
        "exact_source_quote": "外观",
        "canonical_locator": {"source_block_id": "BLK-1"},
        "source_category": "primary_table_measurement",
        "table_provenance": {"table_id": "TBL-1"},
        "sample_method_dependency": {},
        "existing_candidate_bindings": [],
        "canonical_evidence_aliases": [],
        "semantic_equivalent_candidate_ids": [],
        "recommended_disposition": disposition,
        "deterministic_rule": "test-rule",
        "python_deterministic": deterministic,
    }


def test_context_only_evidence_does_not_create_candidate() -> None:
    rows = _deterministic_rows(
        [_matrix_row(evidence_id="EVD-1", disposition="context_only")]
    )
    assert rows[0]["candidate_creation_authorized"] is False
    assert rows[0]["target_candidate_ids"] == []


def test_existing_candidate_support_does_not_duplicate_fact() -> None:
    row = _matrix_row(
        evidence_id="EVD-1",
        disposition="supports_existing_candidate",
    )
    row["semantic_equivalent_candidate_ids"] = ["CAND-1"]
    result = _deterministic_rows([row])[0]
    assert result["target_candidate_ids"] == ["CAND-1"]
    assert result["candidate_creation_authorized"] is False


def test_duplicate_alias_is_deterministic_without_candidate() -> None:
    row = _matrix_row(evidence_id="EVD-ALIAS", disposition="duplicate_or_alias")
    row["canonical_evidence_representative"] = "EVD-CANON"
    result = _deterministic_rows([row])[0]
    assert result["canonical_evidence_representative"] == "EVD-CANON"
    assert result["candidate_creation_authorized"] is False


def test_unresolved_can_remain_for_review_without_fabricated_fact() -> None:
    response = EvidenceRepairResponse(
        repairs=[
            EvidenceRepairDecision(
                evidence_id="EVD-1",
                disposition="unresolved_for_review",
                reason="Context is insufficient.",
                confidence=0.4,
            )
        ]
    )
    validate_repair_response(
        response,
        allowed_evidence_ids={"EVD-1"},
        allowed_candidate_ids=set(),
    )
    assert response.repairs[0].candidate_type is None
    assert response.repairs[0].structured_payload == []


def test_llm_cannot_reference_evidence_outside_batch() -> None:
    response = EvidenceRepairResponse(
        repairs=[
            EvidenceRepairDecision(
                evidence_id="EVD-OUTSIDE",
                disposition="context_only",
                reason="Header only.",
                confidence=0.9,
            )
        ]
    )
    with pytest.raises(EvidenceRepairPlanningError, match="evidence scope"):
        validate_repair_response(
            response,
            allowed_evidence_ids={"EVD-1"},
            allowed_candidate_ids=set(),
        )


def test_new_repair_candidate_requires_bounded_payload_and_validation() -> None:
    response = EvidenceRepairResponse(
        repairs=[
            EvidenceRepairDecision(
                evidence_id="EVD-1",
                disposition="new_candidate_required",
                candidate_type="measurement",
                structured_payload=[
                    RepairPayloadField(key="raw_value", value="45")
                ],
                reason="Explicit table value.",
                confidence=0.95,
            )
        ]
    )
    validate_repair_response(
        response,
        allowed_evidence_ids={"EVD-1"},
        allowed_candidate_ids=set(),
    )
    assert response.repairs[0].candidate_type == "measurement"


def test_raw_response_capture_precedes_future_validation_contract() -> None:
    # The proposal binds raw capture as an execution prerequisite. This unit
    # test guards the response validator itself from accepting any hidden raw
    # evidence/reference field outside the bounded schema.
    schema = EvidenceRepairResponse.model_json_schema()
    decision = schema["$defs"]["EvidenceRepairDecision"]
    assert decision["additionalProperties"] is False


def test_three_plans_are_byte_stable_for_identical_input() -> None:
    payload = {"rows": [_matrix_row(evidence_id="EVD-1", disposition="context_only")]}
    first = _canonical_bytes(copy.deepcopy(payload))
    second = _canonical_bytes(copy.deepcopy(payload))
    third = _canonical_bytes(copy.deepcopy(payload))
    assert first == second == third
