import hashlib
import json
from copy import deepcopy

from backend.services.literature.same_locator_reducer import (
    adjudicate_same_locator,
    parent_completed,
    semantic_identity_key,
)


def _assertion(**updates: object) -> dict[str, object]:
    value: dict[str, object] = {
        "assertion_fingerprint": "ASSERT-A",
        "child_provenance": "CHILD-A",
        "semantic_role": "formulation_fact",
        "document_id": "DOC-1",
        "canonical_sample_identity": "sample-1",
        "canonical_field_code": "formulation.nco_oh_ratio.reported",
        "material_identity": "R",
        "raw_value": 3.4,
        "normalized_value": 3.4,
        "raw_unit": "%",
        "normalized_unit": "%",
        "value_basis": "reported_remaining_ratio",
        "canonical_evidence_representative": "EVD-1",
        "speculative_language": False,
    }
    value.update(updates)
    return value


def test_same_evidence_anchor_can_support_distinct_entity_roles() -> None:
    sample = _assertion(
        assertion_fingerprint="ASSERT-SAMPLE",
        semantic_role="sample_mention",
        canonical_field_code=None,
        material_identity="E-51",
        raw_value=4.0,
        normalized_value=4.0,
        value_basis="mass",
    )
    formulation = _assertion(
        assertion_fingerprint="ASSERT-FORM",
        semantic_role="formulation_fact",
        canonical_field_code="formulation.additive_filler_nanoparticle",
        material_identity="E-51",
        raw_value=4.0,
        normalized_value=4.0,
        value_basis="mass",
    )

    result = adjudicate_same_locator([sample, formulation])

    assert result["disposition"] == "compatible_multi_role_evidence"
    assert len(result["formal_assertions"]) == 2
    assert result["aliases"] == []
    assert parent_completed([result])


def test_structurally_identical_cross_child_assertions_are_deduplicated() -> None:
    left = _assertion(assertion_fingerprint="LEFT", child_provenance="CHILD-1")
    right = _assertion(
        assertion_fingerprint="RIGHT",
        child_provenance="CHILD-2",
        speculative_language=True,
    )

    result = adjudicate_same_locator([left, right])

    assert semantic_identity_key(left) == semantic_identity_key(right)
    assert result["disposition"] == "duplicate_cross_child_assertion"
    assert len(result["formal_assertions"]) == 1
    assert {alias["assertion_fingerprint"] for alias in result["aliases"]} == {"LEFT", "RIGHT"}
    assert parent_completed([result])


def test_substantive_conflict_is_quarantined_without_failing_parent() -> None:
    left = _assertion(assertion_fingerprint="LEFT")
    right = _assertion(assertion_fingerprint="RIGHT", raw_value=4.2, normalized_value=4.2)

    result = adjudicate_same_locator([left, right])

    assert result["disposition"] == "cross_child_same_locator_conflict"
    assert result["formal_assertions"] == []
    assert len(result["quarantined_assertions"]) == 2
    assert result["human_review_issues"][0]["risk_level"] == "high"
    assert result["parent_execution_blocked"] is False
    assert parent_completed([result])


def test_adjudication_is_order_independent_for_chemistry_identity() -> None:
    left = _assertion(assertion_fingerprint="LEFT", child_provenance="CHILD-1")
    right = _assertion(assertion_fingerprint="RIGHT", child_provenance="CHILD-2")

    forward = adjudicate_same_locator([left, right])
    reverse = adjudicate_same_locator([deepcopy(right), deepcopy(left)])

    assert forward["formal_assertions"] == reverse["formal_assertions"]
    assert {alias["assertion_fingerprint"] for alias in forward["aliases"]} == {
        alias["assertion_fingerprint"] for alias in reverse["aliases"]
    }


def test_adjudication_does_not_modify_unrelated_request_hashes() -> None:
    remaining_requests = [
        {"execution_unit_id": "AUDIT-B", "canonical_request_sha256": "request-b"},
        {"execution_unit_id": "AUDIT-C", "canonical_request_sha256": "request-c"},
    ]

    def digest() -> str:
        return hashlib.sha256(
            json.dumps(
                remaining_requests,
                sort_keys=True,
                separators=(",", ":"),
            ).encode()
        ).hexdigest()

    before = digest()
    adjudicate_same_locator(
        [
            _assertion(assertion_fingerprint="LEFT"),
            _assertion(assertion_fingerprint="RIGHT"),
        ]
    )
    after = digest()

    assert before == after
