from __future__ import annotations

from backend.services.literature.patent_stage3b_execution import _validate_response


def _pack(*, targets: list[str], kind: str = "sample_identity") -> dict:
    return {
        "pack_id": "RPACK-TEST",
        "pack_kind": kind,
        "target_candidate_ids": targets,
        "candidate_ids": targets,
        "allowed_evidence_ids": ["EVD-1"],
        "allowed_canonical_sample_ids": ["SMP-1"],
        "allowed_canonical_test_method_ids": [],
    }


def _suggestion(source: str, target: str | None = None) -> dict:
    return {
        "source_candidate_id": source,
        "target_candidate_id": target,
        "target_canonical_id": None,
        "decision": "distinct_sample",
        "evidence_ids": ["EVD-1"],
        "reason": "The patent identifies separate executed intermediates.",
        "confidence": 1.0,
    }


def test_node_set_response_is_accepted() -> None:
    terminal, rows, coverage = _validate_response(
        {
            "pack_id": "RPACK-TEST",
            "suggestions": [_suggestion("A"), _suggestion("B")],
        },
        _pack(targets=["A", "B"]),
    )
    assert terminal == "validated_distinct_relation"
    assert len(rows) == 2
    assert coverage["coverage_mode"] == "node_set_exact"


def test_two_node_symmetric_edge_is_accepted_once() -> None:
    terminal, rows, coverage = _validate_response(
        {
            "pack_id": "RPACK-TEST",
            "suggestions": [_suggestion("A", "B")],
        },
        _pack(targets=["A", "B"]),
    )
    assert terminal == "validated_distinct_relation"
    assert len(rows) == 1
    assert coverage == {
        "coverage_mode": "unordered_pair_exact",
        "expected_pair_count": 1,
        "covered_pair_count": 1,
    }


def test_unresolved_procedure_is_terminal_not_formal() -> None:
    terminal, rows, coverage = _validate_response(
        {
            "pack_id": "RPACK-TEST",
            "suggestions": [
                {
                    **_suggestion("A"),
                    "decision": "unresolved",
                    "evidence_ids": [],
                }
            ],
        },
        _pack(targets=["A"], kind="procedure_assignment"),
    )
    assert terminal == "unresolved_for_review"
    assert rows[0]["decision"] == "unresolved"
    assert coverage["coverage_mode"] == "node_set_exact"
