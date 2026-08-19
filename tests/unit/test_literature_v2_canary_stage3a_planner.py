from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from backend.services.literature.canary_stage3a_planner import DOCUMENT_ORDER, plan

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/01_manifest/corpus_manifest.csv",
    "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2",
)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


@pytest.fixture(scope="module")
def planned(tmp_path_factory: pytest.TempPathFactory) -> tuple[dict[str, Any], Path]:
    root = tmp_path_factory.mktemp("canary-stage3a-plan")
    result = plan(output_root=root)
    return result, root


def test_stage2_unresolved_is_explicitly_handed_off(
    planned: tuple[dict[str, Any], Path],
) -> None:
    _, root = planned
    rows = _jsonl(root / "stage2_unresolved_handoff.jsonl")
    assert len(rows) == 4
    assert {row["unresolved_type"] for row in rows} == {
        "section_map_coverage_mismatch",
        "chunk_classification_missing_target",
    }
    assert all(row["downstream_handling"] == "ambiguous_stage2_context" for row in rows)
    assert all(row["direct_promotion_allowed"] is False for row in rows)
    assert all(row["block_ids"] and row["raw_response_sha256"] for row in rows)


def test_excluded_scopes_have_no_source_fact_tasks_and_tasks_are_selective(
    planned: tuple[dict[str, Any], Path],
) -> None:
    _, root = planned
    for document_id in DOCUMENT_ORDER:
        rows = _jsonl(root / document_id / "stage3a_context_pack_dispositions.jsonl")
        excluded = [
            row
            for row in rows
            if row["disposition"]
            in {"excluded_claim_reference_background", "secondary_context_only"}
        ]
        assert all(not row["task_families"] for row in excluded)
        assert all(len(row["task_families"]) < 4 for row in rows)
        assert all(row["silent_drop"] is False for row in rows)


def test_extraction_owners_and_feasibility_are_strict(
    planned: tuple[dict[str, Any], Path],
) -> None:
    _, root = planned
    for document_id in DOCUMENT_ORDER:
        units = _jsonl(root / document_id / "stage3a_extraction_batches.jsonl")
        target_ids = [target for unit in units for target in unit["target_ids"]]
        assert len(target_ids) == len(set(target_ids))
        assert all(unit["serialized_input_tokens"] < 45_000 for unit in units)
        assert all(unit["worst_case_json_tokens"] < 6_000 for unit in units)
        assert all(unit["model_tier"] == "pro" for unit in units)
        assert all(unit["reasoning_effort"] not in {"high", "max"} for unit in units)


def test_table_inventory_preserves_header_cell_and_sample_provenance(
    planned: tuple[dict[str, Any], Path],
) -> None:
    _, root = planned
    for document_id in DOCUMENT_ORDER:
        rows = _jsonl(root / document_id / "stage3a_table_inventory.jsonl")
        for row in rows:
            assert "header_paths" in row
            assert "data_cell_ids" in row
            assert "data_cell_evidence_ids" in row
            assert "sample_axis_cell_ids" in row
            if row["extraction_eligibility"] == "eligible":
                assert row["cell_locator_complete"] is True
                assert row["header_path_resolved"] is True
                assert row["task_families"]


def test_completeness_has_no_feedback_loop_and_unique_evidence_terminal(
    planned: tuple[dict[str, Any], Path],
) -> None:
    _, root = planned
    for document_id in DOCUMENT_ORDER:
        payload = json.loads(
            (root / document_id / "stage3a_completeness_plan.json").read_text()
        )
        evidence_rows = payload["evidence_coverage_plan"]
        evidence_ids = [row["evidence_id"] for row in evidence_rows]
        assert len(evidence_ids) == len(set(evidence_ids))
        assert payload["unique_initial_terminal_disposition_per_evidence"] is True
        assert all(
            row["initial_terminal_disposition"] in payload["evidence_terminal_dispositions"]
            for row in evidence_rows
        )
        assert all(
            unit["same_wave_completeness_feedback_as_input"] is False
            for unit in payload["conditional_provider_units"]
        )
        assert payload["base_candidate_snapshot_available"] is False
        assert payload["provider_ready"] is False


def test_three_replans_are_stable_and_zero_call(
    planned: tuple[dict[str, Any], Path],
) -> None:
    result, root = planned
    proof = json.loads((root / "canary_stage3a_stability_proof.json").read_text())
    assert proof["stable"] is True
    assert len(set(proof["run_payload_sha256"])) == 1
    assert proof["provider_calls"] == 0
    assert result["provider_calls"] == 0
    assert result["mock_calls"] == 0
    assert result["fallback_calls"] == 0
    assert result["ocr_calls"] == 0
