from __future__ import annotations

from typing import Any

from backend.services.literature.stage3a_evidence_repair_execution import (
    APPROVED_EVIDENCE_ID,
    _appearance_candidates,
    _final_llm_disposition,
)


def _provider_result(disposition: str) -> dict[str, Any]:
    return {
        "response_sha256": "response-sha",
        "response": {
            "repairs": [
                {
                    "evidence_id": APPROVED_EVIDENCE_ID,
                    "disposition": disposition,
                    "existing_candidate_ids": (
                        ["CAND-SAMP-C04B14E6646B63F6"]
                        if disposition == "supports_existing_candidate"
                        else []
                    ),
                    "candidate_type": None,
                    "canonical_field_code": None,
                    "sample_id": None,
                    "test_method_id": None,
                    "structured_payload": [],
                    "reason": "The isolated label is ambiguous.",
                    "confidence": 0.73,
                }
            ]
        },
    }


def test_distinct_locator_support_is_deferred_instead_of_similarity_bound() -> None:
    disposition = _final_llm_disposition(
        _provider_result("supports_existing_candidate")
    )

    assert disposition["suggested_disposition"] == "supports_existing_candidate"
    assert disposition["disposition"] == "unresolved_for_review"
    assert disposition["existing_candidate_ids"] == []
    assert disposition["candidate_creation_authorized"] is False
    assert disposition["python_validation_status"] == "deferred"


def test_noncreating_context_disposition_is_preserved() -> None:
    disposition = _final_llm_disposition(_provider_result("context_only"))

    assert disposition["disposition"] == "context_only"
    assert disposition["python_validation_status"] == "validated"
    assert disposition["candidate_creation_authorized"] is False


def test_appearance_candidates_are_evidence_bound_and_quarantined() -> None:
    def row(
        evidence_id: str,
        quote: str,
        column: int,
        header_path: list[str],
    ) -> dict[str, Any]:
        return {
            "evidence_id": evidence_id,
            "exact_source_quote": quote,
            "table_provenance": {
                "table_id": "TBL-516E94A439E78E0DBA97",
                "cell_id": f"CELL-{column}",
                "row_index": 3,
                "column_index": column,
                "header_path": header_path,
            },
        }

    matrix = {
        "rows": [
            row(
                "EVD-8A218DA31F67F3AB5119",
                "乳白色",
                1,
                ["本配方（PVC、PU）", "外观"],
            ),
            row(
                "EVD-658EB79946DFF400AF12",
                "乳白色",
                2,
                ["本配方（PE）", "外观"],
            ),
            row(
                "EVD-10A4E4FB698D95733E93",
                "泛蓝光半透明",
                3,
                ["市售胶黏剂", "外观"],
            ),
        ]
    }

    candidates, issues, by_evidence = _appearance_candidates(matrix=matrix)

    assert len(candidates) == 3
    assert len(issues) == 9
    assert set(by_evidence) == {
        "EVD-8A218DA31F67F3AB5119",
        "EVD-658EB79946DFF400AF12",
        "EVD-10A4E4FB698D95733E93",
    }
    assert {row["raw_payload"]["raw_value"] for row in candidates} == {
        "乳白色",
        "泛蓝光半透明",
    }
    assert all(row["validation_status"] == "quarantined" for row in candidates)
    assert all(row["canonical_field_code"] is None for row in candidates)
    assert all(row["unmapped_concept"] == "appearance" for row in candidates)
    assert all(len(row["depends_on_candidate_ids"]) == 1 for row in candidates)
    assert all(row["cell_evidence_ids"] for row in candidates)
