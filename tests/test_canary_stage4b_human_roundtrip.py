from __future__ import annotations

import pytest

from backend.services.literature.canary_stage4b_human_roundtrip import (
    CanaryHumanRoundTripError,
    _agreement,
    _embedded_anchor,
    _formal_counts,
    _measurement_evidence_ids,
    _targets,
)


def test_embedded_anchor_uses_exact_evidence_locator() -> None:
    row = {
        "exact_source_quote": (
            "[evidence_id=EVD-A block_id=BLK-A page_index=3 block_type=paragraph]\n"
            "first\n\n"
            "[evidence_id=EVD-B block_id=BLK-B page_index=4 block_type=paragraph]\n"
            "second"
        )
    }
    anchor = _embedded_anchor(document_id="DOC", evidence_id="EVD-B", row=row)
    assert anchor.source_quote == "second"
    assert anchor.pdf_page_index == 4
    assert anchor.canonical_locator is not None
    assert anchor.canonical_locator.source_block_id == "BLK-B"


def test_embedded_anchor_fails_without_exact_locator() -> None:
    with pytest.raises(CanaryHumanRoundTripError):
        _embedded_anchor(
            document_id="DOC",
            evidence_id="EVD-B",
            row={"exact_source_quote": "same text without locator"},
        )


def test_human_accept_is_required_for_provisional_targets() -> None:
    row = {
        "review_decision": "accept",
        "llm_status": "llm_validated_provisional",
        "llm_suggested_target_ids": "SMP-A;TM-A",
    }
    assert _targets(row) == ["SMP-A", "TM-A"]
    row["review_decision"] = ""
    assert _targets(row) == []


def test_human_correction_overrides_llm_targets() -> None:
    row = {
        "review_decision": "correct",
        "corrected_target_ids": "SMP-H;TM-H",
        "llm_suggested_target_ids": "SMP-L;TM-L",
    }
    assert _targets(row) == ["SMP-H", "TM-H"]


def test_measurement_evidence_keeps_value_cell_for_accept() -> None:
    row = {
        "review_decision": "accept",
        "llm_suggested_evidence_ids": "EVD-ROW;EVD-COL",
    }
    candidate = {
        "row_header_evidence_ids": ["EVD-ROW"],
        "column_header_evidence_ids": ["EVD-COL"],
        "cell_evidence_ids": ["EVD-VALUE"],
        "evidence_ids": ["EVD-CONTEXT"],
    }
    assert _measurement_evidence_ids(row, candidate) == [
        "EVD-ROW",
        "EVD-COL",
        "EVD-VALUE",
        "EVD-CONTEXT",
    ]


def test_agreement_requires_explicit_human_decision() -> None:
    assert _agreement({"review_decision": "", "llm_suggested_decision": "link_existing"}) is None
    assert _agreement({"review_decision": "accept", "llm_suggested_decision": "link_existing"})
    assert not _agreement(
        {"review_decision": "reject", "llm_suggested_decision": "keep_unresolved"}
    )


def test_formal_counts_count_steps_not_procedure_containers() -> None:
    class Procedure:
        steps = [1, 2, 3]

    class Package:
        samples = [1]
        experiment_series = []
        formulation_facts = []
        procedures = [Procedure()]
        test_methods = []
        measurements = []
        derived_features = []

    assert _formal_counts(Package())["procedure_steps"] == 3
