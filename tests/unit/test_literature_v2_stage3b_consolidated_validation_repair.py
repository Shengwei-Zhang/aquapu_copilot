from __future__ import annotations

import hashlib
import json

import pytest

from backend.services.literature.stage3b_r4_consolidated_validation_repair import (
    ConsolidatedRepairError,
    audit_relation_graph,
    build_evidence_closure,
    parse_relation_response_verbatim,
    terminal_disposition,
    validate_record_evidence,
)


def _pack() -> dict[str, object]:
    return {
        "pack_id": "RPACK-X",
        "pack_kind": "sample_relation",
        "target_candidate_ids": ["A", "B"],
        "candidate_ids": ["A", "B"],
        "allowed_canonical_sample_ids": [],
        "allowed_canonical_test_method_ids": [],
        "allowed_evidence_ids": ["EVD-1"],
        "evidence": [
            {
                "evidence_id": "EVD-1",
                "canonical_evidence_id": "EVD-1",
                "alias_evidence_ids": ["EVD-ALIAS"],
                "canonical_locator": {
                    "source_page_id": "page-index:1",
                    "source_block_id": "BLK-1",
                },
                "exact_source_quote": "sample A and sample B",
            }
        ],
    }


def _response(*, reason: str, decision: str = "distinct_sample") -> str:
    return json.dumps(
        {
            "pack_id": "RPACK-X",
            "suggestions": [
                {
                    "source_candidate_id": "A",
                    "target_candidate_id": "B",
                    "decision": decision,
                    "evidence_ids": [] if decision == "unresolved" else ["EVD-1"],
                    "reason": reason,
                    "confidence": 0.9,
                }
            ],
        }
    )


def test_reason_verbatim_accepts_up_to_2048_without_rewriting() -> None:
    reason = "完整语义理由" * 100
    payload, rows = parse_relation_response_verbatim(
        _response(reason=reason),
        expected_pack_id="RPACK-X",
    )
    assert payload["suggestions"][0]["reason"] == reason
    assert rows[0]["reason_length"] == len(reason)
    assert rows[0]["reason_sha256"] == hashlib.sha256(reason.encode()).hexdigest()


def test_reason_verbatim_rejects_illegal_control_and_overflow() -> None:
    with pytest.raises(ConsolidatedRepairError):
        parse_relation_response_verbatim(
            _response(reason="bad\u0000reason"),
            expected_pack_id="RPACK-X",
        )
    with pytest.raises(ConsolidatedRepairError):
        parse_relation_response_verbatim(
            _response(reason="x" * 2049),
            expected_pack_id="RPACK-X",
        )


def test_pack_evidence_closure_normalizes_only_serialized_alias() -> None:
    closure = build_evidence_closure(_pack())
    result = validate_record_evidence(
        {
            "decision": "distinct_sample",
            "evidence_ids": ["EVD-ALIAS"],
        },
        closure=closure,
    )
    assert result["status"] == "canonical_alias_normalized"
    assert result["canonical_evidence_ids"] == ["EVD-1"]
    assert result["provider_repair_required"] is False


def test_unresolved_without_evidence_is_legal_but_not_formal() -> None:
    result = validate_record_evidence(
        {"decision": "unresolved", "evidence_ids": []},
        closure=build_evidence_closure(_pack()),
    )
    assert result == {
        "status": "unresolved_without_evidence",
        "canonical_evidence_ids": [],
        "formal_edge_allowed": False,
        "provider_repair_required": False,
    }


def test_document_valid_but_unsent_evidence_is_not_pack_bound() -> None:
    result = validate_record_evidence(
        {"decision": "same_sample", "evidence_ids": ["EVD-OTHER"]},
        closure=build_evidence_closure(_pack()),
    )
    assert result["provider_repair_required"] is True
    assert result["status"] == "evidence_outside_request_closure"


def test_two_node_symmetric_graph_coverage_accepts_single_edge() -> None:
    response, _ = parse_relation_response_verbatim(
        _response(reason="Different samples."),
        expected_pack_id="RPACK-X",
    )
    evidence = [
        validate_record_evidence(
            response["suggestions"][0],
            closure=build_evidence_closure(_pack()),
        )
    ]
    graph = audit_relation_graph(
        pack=_pack(),
        coverage={
            "coverage_mode": "ordered_target_once",
            "expected_unordered_pairs": [],
        },
        response=response,
        evidence_results=evidence,
    )
    assert graph["graph_node_coverage_complete"] is True
    assert graph["coverage_complete"] is True
    assert graph["canonical_symmetric_edges"][0]["candidate_a"] == "A"
    assert graph["canonical_symmetric_edges"][0]["candidate_b"] == "B"


def test_directed_relation_does_not_use_unordered_identity() -> None:
    response = json.loads(_response(reason="A variant of B.", decision="variant_of"))
    evidence = [
        validate_record_evidence(
            response["suggestions"][0],
            closure=build_evidence_closure(_pack()),
        )
    ]
    graph = audit_relation_graph(
        pack=_pack(),
        coverage={
            "coverage_mode": "ordered_target_once",
            "expected_unordered_pairs": [],
        },
        response=response,
        evidence_results=evidence,
    )
    assert graph["unordered_edges"] == []
    assert graph["formal_edges"][0]["source_candidate_id"] == "A"
    assert graph["formal_edges"][0]["target_candidate_id"] == "B"


def test_incomplete_measurement_pack_becomes_quarantined_terminal() -> None:
    pack = {**_pack(), "pack_kind": "measurement_linkage"}
    response = {"pack_id": "RPACK-X", "suggestions": []}
    graph = audit_relation_graph(
        pack=pack,
        coverage={
            "coverage_mode": "ordered_target_once",
            "expected_unordered_pairs": [],
        },
        response=response,
        evidence_results=[],
    )
    assert (
        terminal_disposition(
            pack_kind="measurement_linkage",
            response=response,
            graph=graph,
            evidence_results=[],
        )
        == "quarantined_dependency"
    )
