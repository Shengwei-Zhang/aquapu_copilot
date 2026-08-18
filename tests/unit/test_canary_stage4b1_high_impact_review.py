"""Zero-call contract tests for the Canary high-impact review assistant."""

from __future__ import annotations

from backend.services.literature.canary_stage4b1_high_impact_review import (
    HighImpactReviewItem,
    _validated_suggestion,
    classify_tier,
)


def _decision(**updates: object) -> dict[str, object]:
    row: dict[str, object] = {
        "decision_type": "Formulation sample assignment",
        "downstream_impacted_entity_count": 1,
        "potentially_recoverable_measurement_count": 0,
    }
    row.update(updates)
    return row


def _target() -> dict[str, object]:
    return {
        "document_id": "DOC-1",
        "decision_id": "DEC-1",
        "allowed_target_ids": ["SMP-1"],
        "allowed_evidence_ids": ["EVD-1", "EVD-ALIAS"],
        "evidence_whitelist": [
            {
                "evidence_id": "EVD-1",
                "alias_evidence_ids": ["EVD-ALIAS"],
                "canonical_locator": {"locator_type": "logical_line"},
            }
        ],
        "allowed_test_methods": [],
        "candidate": {
            "candidate_id": "CAND-1",
            "validation_status": "quarantined",
            "source_scope": "primary",
            "stage2_context_unresolved": False,
        },
    }


def test_tier_a_is_limited_to_downstream_impact() -> None:
    assert classify_tier(
        _decision(potentially_recoverable_measurement_count=1),
        document_has_potential_measurement=True,
    ) == "A"
    assert classify_tier(
        _decision(downstream_impacted_entity_count=3),
        document_has_potential_measurement=False,
    ) == "A"
    assert classify_tier(
        _decision(), document_has_potential_measurement=False
    ) == "B"


def test_pack_bound_alias_evidence_is_accepted_without_formal_mutation() -> None:
    suggestion = _validated_suggestion(
        HighImpactReviewItem(
            decision_id="DEC-1",
            suggested_decision="assign_sample",
            suggested_target_ids=["SMP-1"],
            evidence_ids=["EVD-ALIAS"],
            confidence=0.9,
            reason="The alias resolves to the serialized canonical locator.",
            review_priority="high",
        ),
        _target(),
    )
    assert suggestion["llm_status"] == "llm_validated_provisional"
    assert suggestion["formal_package_mutated"] is False
    assert suggestion["human_accepted"] is False


def test_out_of_scope_target_and_stage2_unresolved_are_rejected() -> None:
    target = _target()
    target["candidate"] = {
        "candidate_id": "CAND-1",
        "validation_status": "quarantined",
        "source_scope": "primary",
        "stage2_context_unresolved": True,
    }
    suggestion = _validated_suggestion(
        HighImpactReviewItem(
            decision_id="DEC-1",
            suggested_decision="assign_sample",
            suggested_target_ids=["SMP-OTHER"],
            evidence_ids=["EVD-1"],
            confidence=0.8,
            reason="A deliberately invalid proposal.",
            review_priority="high",
        ),
        target,
    )
    assert suggestion["llm_status"] == "rejected_by_validator"
    assert "target_outside_whitelist" in suggestion["python_validation_errors"]
    assert "stage2_unresolved_cannot_be_recovered" in suggestion["python_validation_errors"]

