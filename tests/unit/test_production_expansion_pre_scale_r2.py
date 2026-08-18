from __future__ import annotations

import json
from pathlib import Path

from backend.services.literature.production_expansion_pre_scale_r2 import (
    OCR_BLOCKED_DOCUMENT_IDS,
    SELECTED_DOCUMENT_IDS,
    _payload_sha,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage3a_recovery_plan import (
    _collision_overlay,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage3a_recovery_runner import (
    _is_dynamic_structured_repair,
)


def test_pre_scale_selection_has_no_ocr_or_gold_overlap() -> None:
    assert len(SELECTED_DOCUMENT_IDS) == 6
    assert len(set(SELECTED_DOCUMENT_IDS)) == 6
    assert not set(SELECTED_DOCUMENT_IDS) & set(OCR_BLOCKED_DOCUMENT_IDS)
    assert sum(value.startswith("PAT-") for value in SELECTED_DOCUMENT_IDS) == 2


def test_pre_scale_payload_hash_is_stable() -> None:
    first = {"documents": list(SELECTED_DOCUMENT_IDS), "provider_calls": 0}
    second = json.loads(json.dumps(first))
    assert _payload_sha(first) == _payload_sha(second)


def test_pre_scale_planner_is_zero_provider_by_contract() -> None:
    source = Path(
        "backend/services/literature/production_expansion_pre_scale_r2.py"
    ).read_text(encoding="utf-8")
    assert '"provider_calls": 0' in source
    assert '"provider_calls_authorized": False' in source


def test_candidate_identity_collision_overlay_rekeys_only_later_variant(
    tmp_path: Path,
) -> None:
    shared = {
        "candidate_id": "CAND-FORM-LEGACY",
        "candidate_type": "formulation_fact",
        "canonical_field_code": "formulation.polyol",
        "evidence_ids": ["EVD-ONE"],
    }
    first = {
        **shared,
        "raw_payload": {
            "local_ref": "FF-1",
            "local_sample_ref": "SMP-1",
            "material_name_raw": "polyol A",
            "raw_value": 50,
            "raw_unit": "g",
        },
    }
    second = {
        **shared,
        "raw_payload": {
            "local_ref": "FF-2",
            "local_sample_ref": "SMP-1",
            "material_name_raw": "polyol B",
            "raw_value": 50,
            "raw_unit": "g",
        },
    }
    progress = tmp_path / "stage3a_batch_progress.json"
    progress.write_text(
        json.dumps(
            {
                "completed_batches": {
                    "BATCH-1": {"candidates": [first, second]},
                }
            }
        ),
        encoding="utf-8",
    )

    overlay = _collision_overlay("DOC-1", progress)

    assert overlay["collision_count"] == 1
    assert overlay["migration_count"] == 1
    assert overlay["migrations"][0]["original_candidate_id"] == "CAND-FORM-LEGACY"
    assert (
        overlay["migrations"][0]["replacement_candidate_id"]
        != "CAND-FORM-LEGACY"
    )
    assert overlay["semantic_fields_changed"] is False


def test_exact_duplicate_candidate_payload_does_not_create_collision_overlay(
    tmp_path: Path,
) -> None:
    candidate = {
        "candidate_id": "CAND-FORM-LEGACY",
        "candidate_type": "formulation_fact",
        "canonical_field_code": "formulation.polyol",
        "evidence_ids": ["EVD-ONE"],
        "raw_payload": {
            "local_ref": "FF-1",
            "local_sample_ref": "SMP-1",
            "material_name_raw": "polyol A",
            "raw_value": 50,
            "raw_unit": "g",
        },
    }
    progress = tmp_path / "stage3a_batch_progress.json"
    progress.write_text(
        json.dumps(
            {
                "completed_batches": {
                    "BATCH-1": {"candidates": [candidate, candidate]},
                }
            }
        ),
        encoding="utf-8",
    )

    overlay = _collision_overlay("DOC-1", progress)

    assert overlay["collision_count"] == 0
    assert overlay["migrations"] == []


def test_approved_json_repair_is_a_formal_frontier_request() -> None:
    unit = {"task": "json_repair"}

    assert _is_dynamic_structured_repair(unit, {"execution_id": "APPROVED"}) is False


def test_only_unapproved_json_repair_consumes_dynamic_repair_reserve() -> None:
    assert _is_dynamic_structured_repair({"task": "json_repair"}, None) is True
    assert _is_dynamic_structured_repair({"task": "completeness"}, None) is False
