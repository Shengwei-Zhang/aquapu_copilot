from __future__ import annotations

import copy

import pytest

from backend.services.literature.stage3a_pipeline import _canonical_json_hash
from backend.services.literature.stage3b_r4_execution import (
    PAIRWISE_POLICY_VERSION,
    RELATION_SYMMETRY_REGISTRY,
    Stage3BR4ExecutionError,
    _coverage_contracts,
    _reason_incremental_proof,
    _runtime_context,
    evaluate_symmetric_multi_reason_fold,
    evaluate_symmetric_reverse_duplicate_fold,
    evaluate_two_node_symmetric_coverage,
    validate_relation_response_with_coverage,
)
from backend.services.literature.stage3b_zero_call_planner import (
    RelationPackResponse,
    Stage3BPlanningError,
    _evidence_review_issues,
    _measurement_precheck,
    _method_identity,
    _sample_preparse,
    validate_relation_pack_response,
)


def _sample(
    index: int,
    *,
    status: str = "dropped",
    code: str | None = None,
    context: str = "CTX-BASE",
) -> dict[str, object]:
    return {
        "candidate_id": f"CAND-SAMP-{index:04d}",
        "candidate_type": "sample_mention",
        "validation_status": status,
        "context_pack_id": context,
        "extraction_batch_id": f"BATCH-{context}",
        "evidence_ids": [f"EVD-{index:04d}"],
        "raw_payload": {
            "sample_code_raw": code,
            "local_ref": f"sample-{index}",
            "source_quote": "250 mL",
        },
    }


def _measurement(
    index: int,
    *,
    status: str = "dropped",
    deps: list[str] | None = None,
    appearance: bool = False,
) -> dict[str, object]:
    return {
        "candidate_id": f"CAND-MEAS-{index:04d}",
        "candidate_type": "measurement",
        "validation_status": status,
        "context_pack_id": "CTX-MEAS",
        "extraction_batch_id": (
            "BATCH-REPAIR-8AAD-APPEARANCE" if appearance else "BATCH-MEAS"
        ),
        "depends_on_candidate_ids": deps or [],
        "issue_codes": [],
        "evidence_ids": [f"EVD-M-{index:04d}"],
        "canonical_field_code": None if appearance else "adhesion.peel_strength",
        "unmapped_concept": "appearance" if appearance else None,
        "raw_payload": {
            "local_sample_ref": None,
            "local_test_method_ref": None,
        },
    }


def test_same_text_different_locator_does_not_auto_merge_sample() -> None:
    candidates = [
        _sample(0, status="validated", context="CTX-A"),
        _sample(1, status="validated", context="CTX-B"),
        *[_sample(index) for index in range(2, 60)],
    ]

    mappings, clusters, candidate_to_sample, _ = _sample_preparse(candidates)

    relevant = [
        row
        for row in mappings
        if row["candidate_id"] in {"CAND-SAMP-0000", "CAND-SAMP-0001"}
    ]
    assert {row["status"] for row in relevant} == {"provider_relation_required"}
    assert not clusters
    assert not candidate_to_sample
    assert all("same_quote_different_locator" in row["merge_prohibitions"] for row in relevant)


def test_evidence_level_unresolved_is_not_candidate_unresolved() -> None:
    [issue] = _evidence_review_issues()
    assert issue["issue_scope"] == "evidence"
    assert issue["status"] == "unresolved_for_review"
    assert issue["candidate_id"] is None
    assert issue["candidate_unresolved"] is False


def test_appearance_quarantine_is_never_promoted() -> None:
    candidates = [_measurement(0, status="quarantined", appearance=True)]
    candidates.extend(_measurement(index) for index in range(1, 279))

    rows = _measurement_precheck(
        candidates=candidates,
        candidate_to_sample={},
        candidate_to_method={},
    )

    appearance = next(row for row in rows if row["candidate_id"] == "CAND-MEAS-0000")
    assert appearance["disposition"] == "quarantine_appearance_no_promotion"
    assert appearance["provider_required"] is False
    assert appearance["formal_contract_valid"] is False


def test_formal_measurement_requires_sample_method_and_evidence() -> None:
    sample = _sample(0, status="validated", code="S-1")
    method = {
        "candidate_id": "CAND-TEST-0000",
        "candidate_type": "test_method",
        "validation_status": "validated",
        "context_pack_id": "CTX-MEAS",
        "extraction_batch_id": "BATCH-MEAS",
        "evidence_ids": ["EVD-T-0000"],
        "raw_payload": {"local_ref": "TM-1"},
    }
    linked = _measurement(
        0,
        status="validated",
        deps=["CAND-SAMP-0000", "CAND-TEST-0000"],
    )
    incomplete = _measurement(1, status="validated", deps=["CAND-SAMP-0000"])
    candidates = [sample, method, linked, incomplete]
    candidates.extend(_measurement(index) for index in range(2, 279))

    rows = _measurement_precheck(
        candidates=candidates,
        candidate_to_sample={"CAND-SAMP-0000": "SMP-1"},
        candidate_to_method={"CAND-TEST-0000": "TM-1"},
    )
    by_id = {row["candidate_id"]: row for row in rows}

    assert by_id["CAND-MEAS-0000"]["disposition"] == "formal_link_ready"
    assert by_id["CAND-MEAS-0000"]["formal_contract_valid"] is True
    assert by_id["CAND-MEAS-0001"]["disposition"] == "provider_linkage_required"
    assert by_id["CAND-MEAS-0001"]["formal_contract_valid"] is False


def test_dry_and_wet_test_methods_have_distinct_identity() -> None:
    base = {
        "property_name_raw": "180 degree peel",
        "canonical_property_code": "adhesion.peel_strength",
        "conditioning_state": "dry",
        "conditioning_medium": None,
    }
    wet = {**base, "conditioning_state": "wet", "conditioning_medium": "water"}

    assert _method_identity(base) != _method_identity(wet)


def test_relation_suggestion_requires_pack_bound_evidence() -> None:
    payload = {
        "pack_id": "RPACK-1",
        "target_candidate_ids": ["CAND-1"],
        "candidate_ids": ["CAND-1", "CAND-2"],
        "allowed_evidence_ids": ["EVD-1"],
        "allowed_canonical_sample_ids": ["SMP-1"],
        "allowed_canonical_test_method_ids": [],
    }
    valid = RelationPackResponse.model_validate(
        {
            "pack_id": "RPACK-1",
            "suggestions": [
                {
                    "source_candidate_id": "CAND-1",
                    "target_candidate_id": "CAND-2",
                    "target_canonical_id": "SMP-1",
                    "decision": "alias_of",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Evidence-bound alias.",
                    "confidence": 0.9,
                }
            ],
        }
    )
    validate_relation_pack_response(response=valid, payload=payload)

    invalid = valid.model_copy(deep=True)
    invalid.suggestions[0].evidence_ids = []
    with pytest.raises(Stage3BPlanningError, match="pack-bound evidence"):
        validate_relation_pack_response(response=invalid, payload=payload)


def test_v1_validator_rejects_pairwise_source_coverage() -> None:
    payload = {
        "pack_id": "RPACK-PAIR",
        "target_candidate_ids": ["CAND-1", "CAND-2", "CAND-3"],
        "candidate_ids": ["CAND-1", "CAND-2", "CAND-3"],
        "allowed_evidence_ids": ["EVD-1"],
        "allowed_canonical_sample_ids": [],
        "allowed_canonical_test_method_ids": [],
    }
    response = RelationPackResponse.model_validate(
        {
            "pack_id": "RPACK-PAIR",
            "suggestions": [
                {
                    "source_candidate_id": "CAND-1",
                    "target_candidate_id": "CAND-2",
                    "decision": "distinct_sample",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Distinct.",
                    "confidence": 0.9,
                },
                {
                    "source_candidate_id": "CAND-1",
                    "target_candidate_id": "CAND-3",
                    "decision": "distinct_sample",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Distinct.",
                    "confidence": 0.9,
                },
                {
                    "source_candidate_id": "CAND-2",
                    "target_candidate_id": "CAND-3",
                    "decision": "distinct_sample",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Distinct.",
                    "confidence": 0.9,
                },
            ],
        }
    )

    with pytest.raises(Stage3BPlanningError, match="target coverage"):
        validate_relation_pack_response(response=response, payload=payload)


def _pairwise_payload() -> dict[str, object]:
    return {
        "pack_id": "RPACK-PAIR",
        "pack_kind": "sample_identity",
        "target_candidate_ids": ["CAND-1", "CAND-2", "CAND-3"],
        "candidate_ids": ["CAND-1", "CAND-2", "CAND-3"],
        "allowed_evidence_ids": ["EVD-1"],
        "allowed_canonical_sample_ids": [],
        "allowed_canonical_test_method_ids": [],
    }


def _pairwise_response(
    decisions: tuple[str, str, str] = (
        "distinct_sample",
        "distinct_sample",
        "distinct_sample",
    ),
) -> RelationPackResponse:
    return RelationPackResponse.model_validate(
        {
            "pack_id": "RPACK-PAIR",
            "suggestions": [
                {
                    "source_candidate_id": source,
                    "target_candidate_id": target,
                    "decision": decision,
                    "evidence_ids": ["EVD-1"],
                    "reason": "Evidence-bound relation.",
                    "confidence": 0.9,
                }
                for (source, target), decision in zip(
                    (
                        ("CAND-1", "CAND-2"),
                        ("CAND-1", "CAND-3"),
                        ("CAND-2", "CAND-3"),
                    ),
                    decisions,
                    strict=True,
                )
            ],
        }
    )


def _pairwise_coverage() -> dict[str, object]:
    sidecar = _coverage_contracts(
        packs=[_pairwise_payload()],
        contracts=[
            {
                "required_response_items": 3,
                "canonical_request_sha256": "request-sha",
                "cache_key": "cache-key",
            }
        ],
    )
    return sidecar["contracts"][0]


def test_pairwise_policy_accepts_exact_unordered_pairs() -> None:
    edges = validate_relation_response_with_coverage(
        response=_pairwise_response(),
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert len(edges) == 3
    assert {tuple((row["candidate_a"], row["candidate_b"])) for row in edges} == {
        ("CAND-1", "CAND-2"),
        ("CAND-1", "CAND-3"),
        ("CAND-2", "CAND-3"),
    }
    assert PAIRWISE_POLICY_VERSION == "pairwise-relation-coverage-policy-v1"


def test_pairwise_policy_rejects_directional_relation() -> None:
    with pytest.raises(Stage3BR4ExecutionError, match="directed relation"):
        validate_relation_response_with_coverage(
            response=_pairwise_response(
                ("alias_of", "distinct_sample", "distinct_sample")
            ),
            payload=_pairwise_payload(),
            coverage=_pairwise_coverage(),
        )
    assert RELATION_SYMMETRY_REGISTRY["alias_of"] == "directed"


def test_pairwise_policy_rejects_reverse_duplicate() -> None:
    response = _pairwise_response()
    response.suggestions[2].source_candidate_id = "CAND-2"
    response.suggestions[2].target_candidate_id = "CAND-1"

    with pytest.raises(Stage3BR4ExecutionError, match="multi-reason fold"):
        validate_relation_response_with_coverage(
            response=response,
            payload=_pairwise_payload(),
            coverage=_pairwise_coverage(),
        )


def test_coverage_sidecar_does_not_change_request_identity() -> None:
    contract = {
        "required_response_items": 3,
        "canonical_request_sha256": "request-sha",
        "cache_key": "cache-key",
    }
    sidecar = _coverage_contracts(
        packs=[_pairwise_payload()],
        contracts=[contract],
    )
    [coverage] = sidecar["contracts"]

    assert coverage["canonical_request_sha256"] == "request-sha"
    assert coverage["cache_key"] == "cache-key"
    assert coverage["metadata_changes_request_identity"] is False


def _reverse_duplicate_response(*, changed_reason: bool = False) -> RelationPackResponse:
    rows: list[dict[str, object]] = []
    for suggestion in _pairwise_response().suggestions:
        forward = suggestion.model_dump(mode="json")
        reverse = {
            **forward,
            "source_candidate_id": forward["target_candidate_id"],
            "target_candidate_id": forward["source_candidate_id"],
        }
        if changed_reason:
            reverse["reason"] = f"{forward['reason']} Additional semantic basis."
        rows.extend([forward, reverse])
    return RelationPackResponse.model_validate(
        {"pack_id": "RPACK-PAIR", "suggestions": rows}
    )


def test_symmetric_reverse_duplicate_fold_is_deterministic() -> None:
    result = evaluate_symmetric_reverse_duplicate_fold(
        response=_reverse_duplicate_response(),
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert result["eligible"] is True
    assert len(result["canonical_edges"]) == 3
    assert all(
        row["raw_record_count"] == 2
        and row["canonical_edge_count"] == 1
        and row["semantic_fields_changed"] is False
        for row in result["canonical_edges"]
    )


def test_symmetric_reverse_duplicate_fold_rejects_reason_change() -> None:
    result = evaluate_symmetric_reverse_duplicate_fold(
        response=_reverse_duplicate_response(changed_reason=True),
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert result["eligible"] is False
    assert result["canonical_edges"] == []
    assert all(
        "reason" in row["differing_semantic_fields"]
        for row in result["pair_comparisons"]
    )


def test_reason_variant_fold_accepts_only_strict_additive_text() -> None:
    proof = _reason_incremental_proof(
        "different composition",
        "different composition and synthesis conditions",
    )

    assert proof["continuous_substring"] is True
    assert proof["token_subsequence"] is True
    assert proof["strict_incremental_compatibility"] is True
    assert proof["added_tokens"] == ["and", "synthesis", "conditions"]


def test_reason_variant_fold_does_not_reorder_symmetric_endpoints() -> None:
    proof = _reason_incremental_proof(
        "A vs B different composition",
        "B vs A different composition and synthesis conditions",
    )

    assert proof["continuous_substring"] is False
    assert proof["token_subsequence"] is False
    assert proof["strict_incremental_compatibility"] is False


def test_multi_reason_fold_preserves_both_verbatim_reasons() -> None:
    response = _reverse_duplicate_response(changed_reason=True)
    result = evaluate_symmetric_multi_reason_fold(
        response=response,
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert result["eligible"] is True
    assert len(result["canonical_edges"]) == 3
    assert result["multiple_reason_variant_edge_count"] == 3
    assert all(
        len(edge["reason_variants"]) == 2
        and edge["reason_information_dropped"] is False
        and edge["semantic_relation_changed"] is False
        for edge in result["canonical_edges"]
    )


def test_multi_reason_fold_rejects_confidence_change() -> None:
    response = _reverse_duplicate_response()
    response.suggestions[1].confidence = 0.8
    result = evaluate_symmetric_multi_reason_fold(
        response=response,
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert result["eligible"] is False
    assert any(
        "confidence" in row["differing_structured_fields"]
        for row in result["pair_comparisons"]
    )


def test_multi_reason_fold_rejects_same_direction_duplicate() -> None:
    response = _reverse_duplicate_response()
    response.suggestions[1].source_candidate_id = "CAND-1"
    response.suggestions[1].target_candidate_id = "CAND-2"
    result = evaluate_symmetric_multi_reason_fold(
        response=response,
        payload=_pairwise_payload(),
        coverage=_pairwise_coverage(),
    )

    assert result["eligible"] is False
    assert "duplicate_is_not_strict_reverse" in result["pair_comparisons"][0][
        "issues"
    ]


def test_two_node_symmetric_coverage_accepts_one_complete_pair() -> None:
    payload = {
        **_pairwise_payload(),
        "target_candidate_ids": ["CAND-1", "CAND-2"],
        "candidate_ids": ["CAND-1", "CAND-2"],
    }
    coverage = {
        "coverage_mode": "ordered_target_once",
        "expected_target_ids": ["CAND-1", "CAND-2"],
    }
    response = RelationPackResponse.model_validate(
        {
            "pack_id": "RPACK-PAIR",
            "suggestions": [
                {
                    "source_candidate_id": "CAND-2",
                    "target_candidate_id": "CAND-1",
                    "decision": "distinct_sample",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Distinct.",
                    "confidence": 0.9,
                }
            ],
        }
    )

    result = evaluate_two_node_symmetric_coverage(
        response=response,
        payload=payload,
        coverage=coverage,
    )
    assert result["eligible"] is True
    [edge] = result["canonical_edges"]
    assert (edge["candidate_a"], edge["candidate_b"]) == ("CAND-1", "CAND-2")
    assert edge["provider_source_candidate_id"] == "CAND-2"
    assert edge["reason"] == "Distinct."


def test_two_node_coverage_rejects_directed_relation() -> None:
    payload = {
        **_pairwise_payload(),
        "target_candidate_ids": ["CAND-1", "CAND-2"],
        "candidate_ids": ["CAND-1", "CAND-2"],
    }
    coverage = {
        "coverage_mode": "ordered_target_once",
        "expected_target_ids": ["CAND-1", "CAND-2"],
    }
    response = RelationPackResponse.model_validate(
        {
            "pack_id": "RPACK-PAIR",
            "suggestions": [
                {
                    "source_candidate_id": "CAND-1",
                    "target_candidate_id": "CAND-2",
                    "decision": "alias_of",
                    "evidence_ids": ["EVD-1"],
                    "reason": "Alias.",
                    "confidence": 0.9,
                }
            ],
        }
    )

    result = evaluate_two_node_symmetric_coverage(
        response=response,
        payload=payload,
        coverage=coverage,
    )
    assert result["eligible"] is False
    assert "relation_is_not_distinct_sample" in result["issues"]


def test_stage3a_payload_change_changes_stage3b_dependency_hash() -> None:
    frozen = {
        "stage3a_hashes": {"candidates": "old"},
        "candidate": {"candidate_id": "CAND-1", "evidence_ids": ["EVD-1"]},
    }
    changed = copy.deepcopy(frozen)
    changed["candidate"]["evidence_ids"] = ["EVD-2"]

    assert _canonical_json_hash(frozen) != _canonical_json_hash(changed)


def test_relation_response_contract_limits_pack_targets() -> None:
    with pytest.raises(ValueError):
        RelationPackResponse.model_validate(
            {
                "pack_id": "RPACK-OVERFLOW",
                "suggestions": [
                    {
                        "source_candidate_id": f"CAND-{index}",
                        "decision": "unresolved",
                        "evidence_ids": ["EVD-1"],
                        "reason": "Unresolved.",
                        "confidence": 0.5,
                    }
                    for index in range(11)
                ],
            }
        )


def test_stage3b_r4_runtime_context_freezes_output_and_thinking() -> None:
    context = _runtime_context(
        {
            "pack_kind": "sample_identity",
            "context_pack_ids": ["CTX-1"],
            "table_ids": [],
        }
    )

    assert context.metadata["explicit_thinking_mode"] == "disabled"
    assert context.metadata["max_output_tokens_override"] == 8192
    assert context.metadata["strict_no_recovery"] is True
