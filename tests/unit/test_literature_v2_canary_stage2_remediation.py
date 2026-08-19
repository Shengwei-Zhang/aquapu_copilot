from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import pytest

from backend.core.config import Settings
from backend.services.literature.canary_batch_execution import DOCUMENTS
from backend.services.literature.canary_stage2_remediation import (
    R1_ROOT_REL,
    _greedy_units,
    _plan_document,
    _root,
    build_section_segments,
    plan,
    validate_singleton_profile_array,
)
from backend.services.literature.stage2_pipeline import Stage2PipelineService


def _patent_repair_payload() -> dict[str, Any]:
    root = _root()
    path = next(
        (root / R1_ROOT_REL / "raw_provider_responses" / "PAT-7A94C83A6C17").glob(
            "json_repair-*/*.json"
        )
    )
    capture = json.loads(path.read_text(encoding="utf-8"))
    return cast(dict[str, Any], json.loads(capture["raw_final_content"]))


def _evidence_ids(payload: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(payload, dict):
        for key, value in payload.items():
            if key == "evidence_ids" and isinstance(value, list):
                found.update(str(item) for item in value)
            else:
                found.update(_evidence_ids(value))
    elif isinstance(payload, list):
        for item in payload:
            found.update(_evidence_ids(item))
    return found


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_execution_r1/"
    "raw_provider_responses/PAT-7A94C83A6C17"
)
def test_singleton_profile_array_compatibility_is_narrow() -> None:
    payload = _patent_repair_payload()
    known = _evidence_ids(payload)
    profile, result = validate_singleton_profile_array(
        json.dumps([payload], ensure_ascii=False),
        known_evidence_ids=known,
    )
    assert profile is not None
    assert result["eligible"] is True
    assert result["reason"] == "migrated_validated_singleton_array"

    profile, result = validate_singleton_profile_array(
        json.dumps([payload, payload], ensure_ascii=False),
        known_evidence_ids=known,
    )
    assert profile is None
    assert result["reason"] == "array_length_not_one"

    invalid = {**payload, "document_id": None}
    profile, result = validate_singleton_profile_array(
        json.dumps([invalid], ensure_ascii=False),
        known_evidence_ids=known,
    )
    assert profile is None
    assert result["reason"] == "schema_invalid"


@pytest.mark.artifact_data(
    "data/real_data/literature/01_manifest/corpus_manifest.csv"
)
def test_section_segments_cover_contiguous_remaining_blocks_once() -> None:
    settings = Settings(project_root=_root())
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(
        settings.literature_v2_manifest_path,
        "LIT-BE96EA1BB581",
    )
    artifact = service._load_or_parse(entry)
    blocks = [block.block_id for block in artifact.blocks if block.raw_text.strip()]
    excluded = set(blocks[20:30])
    segments = build_section_segments(artifact, excluded_block_ids=excluded)
    flattened = [block_id for segment in segments for block_id in segment["block_ids"]]
    assert flattened == [block_id for block_id in blocks if block_id not in excluded]
    assert len(flattened) == len(set(flattened))
    assert all("disposition" not in segment for segment in segments)
    assert all("completeness_issues" not in segment for segment in segments)


def test_output_feasibility_splits_before_provider_ready() -> None:
    def freeze(items: list[int], index: int) -> dict[str, Any]:
        if len(items) > 4:
            raise RuntimeError("worst-case output exceeded")
        return {"execution_id": str(index), "items": items}

    units = _greedy_units(list(range(11)), freeze=freeze, max_items=10)
    assert [len(unit["items"]) for unit in units] == [4, 4, 3]
    assert [item for unit in units for item in unit["items"]] == list(range(11))


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_execution_r1/"
    "canary_aggregate_ledger.json"
)
def test_actual_r1_child_reuse_is_strict_and_local() -> None:
    settings = Settings(project_root=_root())
    thesis = next(row for row in DOCUMENTS if row["document_id"] == "LIT-E41A64C91F28")
    result = _plan_document(settings, thesis, settings.project_root / R1_ROOT_REL)
    children = result["reuse_validation"]["section_children"]
    reusable = [row for row in children if row["status"] == "migrated_validated_child"]
    incompatible = [row for row in children if row["status"] == "cache_incompatible"]
    assert len(reusable) == 9
    assert incompatible
    assert any("raw_response_block_coverage_mismatch" in row["reasons"] for row in incompatible)
    covered = {block_id for row in reusable for block_id in row["block_ids"]}
    planned_section_blocks = {
        block_id
        for unit in result["units"]
        if unit["stage"] == "section_map"
        for block_id in unit["block_ids"]
    }
    assert covered.isdisjoint(planned_section_blocks)


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_execution_r1/"
    "canary_aggregate_ledger.json"
)
def test_zero_call_plan_is_stable_and_classification_batches_are_sized(
    tmp_path: Path,
) -> None:
    payload = plan(output_root=tmp_path)
    assert payload["provider_calls"] == 0
    stability = json.loads(
        (tmp_path / "canary_stage2_r2_stability_proof.json").read_text(encoding="utf-8")
    )
    assert stability["stable"] is True
    assert len(set(stability["three_replan_payload_sha256"])) == 1
    for path in tmp_path.glob("*/stage2_r2_execution_units.jsonl"):
        units = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        classifications = [unit for unit in units if unit["stage"] == "chunk_classification"]
        assert classifications
        assert all(6 <= len(unit["target_ids"]) <= 10 for unit in classifications)
        assert all(unit["serialized_input_tokens"] <= 45_000 for unit in units)
        assert all(unit["worst_case_output_tokens"] < 6_000 for unit in units)
