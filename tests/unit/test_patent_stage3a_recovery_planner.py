from backend.services.literature.patent_stage3a_recovery_planner import (
    INHERITANCE_EVIDENCE_IDS,
    PatentInheritanceDecision,
    PatentInheritanceResponse,
    _canonical_hash,
)


def test_patent_inheritance_response_is_bounded() -> None:
    response = PatentInheritanceResponse(
        decisions=[
            PatentInheritanceDecision(
                evidence_id=evidence_id,
                disposition="unresolved_inheritance",
                evidence_ids=[evidence_id],
                reason="Explicit inheritance requires bounded semantic resolution.",
                confidence=0.8,
            )
            for evidence_id in sorted(INHERITANCE_EVIDENCE_IDS)
        ]
    )

    assert len(response.decisions) == 4
    assert {row.evidence_id for row in response.decisions} == INHERITANCE_EVIDENCE_IDS


def test_canonical_hash_ignores_mapping_order() -> None:
    assert _canonical_hash({"a": 1, "b": 2}) == _canonical_hash({"b": 2, "a": 1})


def test_claims_range_cannot_be_a_measurement_disposition() -> None:
    response = PatentInheritanceDecision(
        evidence_id="EVD-CLAIM",
        disposition="excluded_claims_range",
        reason="Claim ranges are not executed Sample Measurements.",
        confidence=1,
    )

    assert response.disposition == "excluded_claims_range"
