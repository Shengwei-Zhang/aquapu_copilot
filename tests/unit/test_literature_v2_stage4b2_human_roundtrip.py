from __future__ import annotations

import copy
from typing import Any

import pytest

from backend.services.literature import stage4b2_human_roundtrip as roundtrip


def _snapshot() -> dict[str, Any]:
    headers = [
        "measurement_id",
        "source_value",
        "resolution_decision",
        "replacement_test_method_id",
        "replacement_evidence_ids",
        "reviewer_comment",
    ]
    reference_values = [
        headers,
        ["MEAS-1", "7.24", None, None, None, None],
    ]
    return {
        "reference": {
            roundtrip.REVIEW_SHEET: {
                "values": reference_values,
                "formulas": [[None] * len(headers) for _ in range(2)],
            }
        },
        "filled": {
            roundtrip.REVIEW_SHEET: {
                "values": copy.deepcopy(reference_values),
                "formulas": [[None] * len(headers) for _ in range(2)],
            }
        },
    }


def test_only_round_two_human_columns_may_change() -> None:
    snapshot = _snapshot()
    snapshot["filled"][roundtrip.REVIEW_SHEET]["values"][1][2] = "defer"
    snapshot["filled"][roundtrip.REVIEW_SHEET]["values"][1][5] = "reviewed"

    assert roundtrip._compare_snapshot(snapshot) == []


def test_nonhuman_source_value_change_fails_preflight() -> None:
    snapshot = _snapshot()
    snapshot["filled"][roundtrip.REVIEW_SHEET]["values"][1][1] = "7.25"

    issues = roundtrip._compare_snapshot(snapshot)

    assert issues[0]["issue_code"] == "non_human_cell_modified"


def test_formula_change_is_never_a_human_edit() -> None:
    snapshot = _snapshot()
    snapshot["filled"][roundtrip.REVIEW_SHEET]["formulas"][1][1] = "=1+1"

    issues = roundtrip._compare_snapshot(snapshot)

    assert issues[0]["issue_code"] == "workbook_formula_modified"


@pytest.mark.artifact_data(
    "data/real_data/literature/10_stage4b1/documents/real/THS-EF260825E03E/"
    "revisions/stage4b1-human-roundtrip-r1/reviewed_document_package.json"
)
def test_current_round_two_graph_has_no_cycle_or_duplicate() -> None:
    base = roundtrip._package(
        roundtrip.STAGE4B1_ROUNDTRIP / "reviewed_document_package.json"
    )
    source = roundtrip._package(
        roundtrip.STAGE3C_DIR / "normalized_document_package.json"
    )
    decisions = roundtrip._read_jsonl(
        roundtrip.OUTPUT_DIR / "round2_human_decisions.jsonl"
    )

    methods, _aliases, graph = roundtrip._build_method_identity_graph(
        decisions=decisions,
        base=base,
        source=source,
    )

    assert len(methods) == 7
    assert graph["restored_test_method_count"] == 0
    assert graph["replacement_cycle_count"] == 0
    assert graph["one_to_many_ambiguity_count"] == 0


@pytest.mark.artifact_data(
    "data/real_data/literature/10_stage4b1/documents/real/THS-EF260825E03E/"
    "revisions/stage4b1-human-roundtrip-r1/reviewed_document_package.json"
)
def test_one_rejected_method_cannot_map_to_multiple_targets() -> None:
    base = roundtrip._package(
        roundtrip.STAGE4B1_ROUNDTRIP / "reviewed_document_package.json"
    )
    source = roundtrip._package(
        roundtrip.STAGE3C_DIR / "normalized_document_package.json"
    )
    decisions = roundtrip._read_jsonl(
        roundtrip.OUTPUT_DIR / "round2_human_decisions.jsonl"
    )
    relink = next(
        row
        for row in decisions
        if row["resolution_decision"] == "relink_method"
    )
    conflicting = {
        **relink,
        "measurement_id": "MEAS-D051CD8CA9CC365E",
        "replacement_test_method_id": "TM-270B71D16DCF0D93",
    }

    with pytest.raises(RuntimeError, match="One-to-many"):
        roundtrip._build_method_identity_graph(
            decisions=[relink, conflicting],
            base=base,
            source=source,
        )
