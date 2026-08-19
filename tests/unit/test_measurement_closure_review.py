"""Tests for evidence-bound, delegated Measurement closure."""

import pytest

from backend.core.config import Settings
from backend.services.literature.measurement_closure_review import (
    DOCUMENTS,
    NO_PROMOTION_REASONS,
    build_reviewed_payloads,
)
from backend.services.literature.release import validate_release_readiness

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/14_release_hardening/"
    "pre-release-hardening-r1/packages"
)


def test_measurement_closure_is_deterministic_and_evidence_bound() -> None:
    settings = Settings()
    first, first_matrix = build_reviewed_payloads(settings)
    second, second_matrix = build_reviewed_payloads(settings)

    assert first == second
    assert first_matrix == second_matrix
    assert sum(len(payload["measurements"]) for payload in first.values()) == 73
    assert {
        document_id
        for document_id, payload in first.items()
        if not payload["measurements"]
    } == set(NO_PROMOTION_REASONS)
    assert set(first) == set(DOCUMENTS)
    for payload in first.values():
        assert validate_release_readiness(payload)["valid"] is True
        evidence_ids = {item["evidence_id"] for item in payload["evidence_anchors"]}
        for measurement in payload["measurements"]:
            assert measurement["human_review_status"] == "not_reviewed"
            assert measurement["llm_audit_status"] == "ai_final_approved"
            assert set(measurement["evidence_ids"]).issubset(evidence_ids)


def test_measurement_closure_preserves_known_fail_closed_cases() -> None:
    payloads, matrices = build_reviewed_payloads(Settings())

    assert payloads["LIT-7D3FC1E75EF3"]["measurements"] == []
    assert payloads["LIT-F66C749FA762"]["measurements"] == []
    for document_id in ("LIT-7D3FC1E75EF3", "LIT-F66C749FA762"):
        closure = [
            row for row in matrices[document_id] if row["record_type"] == "document_closure"
        ]
        assert len(closure) == 1
        assert closure[0]["final_disposition"] == "closed_without_formal_measurement"


def test_contact_angle_uses_exact_table_cell_not_discussion_rounding() -> None:
    payloads, _ = build_reviewed_payloads(Settings())
    pawpu4 = next(
        item
        for item in payloads["LIT-BE96EA1BB581"]["measurements"]
        if item["sample_id"] == "SMP-41B6BDB14C11E065"
    )
    assert pawpu4["raw_value"] == "79.47"
    assert pawpu4["source_priority"] == "table"
