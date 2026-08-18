from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from backend.services.literature import stage4b2_method_dependency as stage4b2


@pytest.fixture
def dependency_fixture(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    accepted = SimpleNamespace(
        test_methods=[SimpleNamespace(test_method_id="TM-ACCEPTED")]
    )
    original = SimpleNamespace(
        test_methods=[SimpleNamespace(test_method_id="TM-REJECTED")]
    )

    def fake_package(path: Any) -> Any:
        if path == stage4b2.STAGE3C_DIR / "normalized_document_package.json":
            return original
        return accepted

    monkeypatch.setattr(stage4b2, "_package", fake_package)
    monkeypatch.setattr(
        stage4b2,
        "_evidence_index",
        lambda: {"EVD-RESTORE": {"evidence_id": "EVD-RESTORE"}},
    )
    return [
        {
            "measurement_id": "MEAS-1",
            "original_test_method_id": "TM-REJECTED",
        }
    ]


def test_unresolved_dependency_conflict_is_hard_failure(
    dependency_fixture: list[dict[str, Any]],
) -> None:
    result = stage4b2.validate_dependency_consistency(
        matrix=dependency_fixture
    )

    assert result["status"] == "blocked"
    assert result["conflict_count"] == 1
    assert result["issues"][0]["issue_code"] == (
        "human_decision_dependency_conflict"
    )


def test_measurement_corrected_method_resolves_dependency(
    dependency_fixture: list[dict[str, Any]],
) -> None:
    result = stage4b2.validate_dependency_consistency(
        matrix=dependency_fixture,
        overlay_rows=[
            {
                "measurement_id": "MEAS-1",
                "corrected_test_method_id": "TM-ACCEPTED",
            }
        ],
    )

    assert result["valid"] is True


def test_rejected_method_replacement_resolves_dependency(
    dependency_fixture: list[dict[str, Any]],
) -> None:
    result = stage4b2.validate_dependency_consistency(
        matrix=dependency_fixture,
        method_overlay_rows=[
            {
                "test_method_id": "TM-REJECTED",
                "replacement_test_method_id": "TM-ACCEPTED",
                "method_rejection_reason": "duplicate_merge",
            }
        ],
    )

    assert result["valid"] is True


@pytest.mark.parametrize("decision", ["reject_measurement", "defer"])
def test_explicit_nonpromotion_resolves_dependency(
    dependency_fixture: list[dict[str, Any]],
    decision: str,
) -> None:
    result = stage4b2.validate_dependency_consistency(
        matrix=dependency_fixture,
        overlay_rows=[
            {
                "measurement_id": "MEAS-1",
                "resolution_decision": decision,
            }
        ],
    )

    assert result["valid"] is True


def test_invalid_method_rejection_reason_fails_closed(
    dependency_fixture: list[dict[str, Any]],
) -> None:
    result = stage4b2.validate_dependency_consistency(
        matrix=dependency_fixture,
        method_overlay_rows=[
            {
                "test_method_id": "TM-REJECTED",
                "replacement_test_method_id": "TM-ACCEPTED",
                "method_rejection_reason": "guess",
            }
        ],
    )

    assert result["valid"] is False
    assert {item["issue_code"] for item in result["issues"]} == {
        "invalid_method_rejection_reason",
        "human_decision_dependency_conflict",
    }


def test_additive_contract_never_mutates_round_one_decisions() -> None:
    contract = stage4b2.additive_review_contract()

    assert contract["append_only"] is True
    assert contract["existing_human_decisions_mutable"] is False
    assert contract["automatic_quarantine_closes_conflict"] is False
    assert contract["entity_extensions"]["Measurements"]["fields"] == [
        "corrected_test_method_id"
    ]
    assert contract["entity_extensions"]["Test_Methods"]["fields"] == [
        "replacement_test_method_id",
        "method_rejection_reason",
    ]
