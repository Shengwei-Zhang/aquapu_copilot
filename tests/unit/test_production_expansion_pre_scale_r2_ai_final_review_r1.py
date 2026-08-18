from backend.services.literature import (
    production_expansion_pre_scale_r2_ai_final_review_r1 as review,
)


def _snapshot(document_id: str) -> dict[str, object]:
    return {"source_sha256": {document_id: "a" * 64}}


def _row(
    candidate_id: str,
    document_id: str,
    *,
    raw_value: float | None,
    raw_unit: str | None,
) -> dict[str, object]:
    return {
        "candidate_id": candidate_id,
        "decision_id": f"UPSTREAM-{candidate_id}",
        "document_id": document_id,
        "canonical_field_code": "mechanical.tensile_strength",
        "raw_value": raw_value,
        "raw_unit": raw_unit,
        "llm_status": "llm_validated_provisional",
        "llm_suggested_decision": "assign_sample",
        "llm_suggested_target_ids": ["SMP-1"],
        "llm_suggested_evidence_ids": ["EVD-1"],
        "evidence_ids": ["EVD-1"],
    }


def test_swapped_table_value_is_rejected() -> None:
    document_id = "LIT-7D3FC1E75EF3"
    decision = review._decision(  # noqa: SLF001
        _row(
            "CAND-MEAS-4F840119978CFA4B",
            document_id,
            raw_value=12.5,
            raw_unit="MPa",
        ),
        _snapshot(document_id),
    )
    assert decision["review_decision"] == "reject_candidate"
    assert decision["reason_code"] == "table2_value_column_mismatch"
    assert decision["formal_entity_created"] is False
    assert decision["human_accepted"] is False


def test_nonquantitative_measurement_is_excluded() -> None:
    document_id = "LIT-F93F05AF99DF"
    decision = review._decision(  # noqa: SLF001
        _row("CAND-MEAS-NO-VALUE", document_id, raw_value=None, raw_unit=None),
        _snapshot(document_id),
    )
    assert decision["terminal_class"] == "excluded_invalid"
    assert decision["reason_code"] == "no_reported_numeric_value"
    assert decision["candidate_promoted"] is False


def test_wpu4_fact_is_not_relinked_to_wpu6() -> None:
    document_id = "LIT-F66C749FA762"
    decision = review._decision(  # noqa: SLF001
        _row("CAND-MEAS-VALID-VALUE", document_id, raw_value=37.02, raw_unit="MPa"),
        _snapshot(document_id),
    )
    assert decision["review_decision"] == "keep_unresolved"
    assert decision["reason_code"] == "WPU4_not_in_canonical_sample_whitelist"
    assert decision["manual_action_required"] is False


def test_zero_sample_document_does_not_bypass_dependency() -> None:
    document_id = "LIT-F93F05AF99DF"
    decision = review._decision(  # noqa: SLF001
        _row("CAND-MEAS-VALID-VALUE", document_id, raw_value=18.0, raw_unit="MPa"),
        _snapshot(document_id),
    )
    assert decision["review_decision"] == "keep_unresolved"
    assert decision["reason_code"] == "stage3b_has_zero_canonical_samples"
    assert decision["formal_entity_created"] is False


def test_decision_identity_is_stable() -> None:
    document_id = "LIT-F66C749FA762"
    row = _row("CAND-MEAS-STABLE", document_id, raw_value=2.27, raw_unit="%")
    first = review._decision(row, _snapshot(document_id))  # noqa: SLF001
    second = review._decision(row, _snapshot(document_id))  # noqa: SLF001
    assert first == second
