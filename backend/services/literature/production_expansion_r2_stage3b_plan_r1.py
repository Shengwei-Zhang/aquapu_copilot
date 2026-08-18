"""Zero-provider Stage 3B plan for the six Expansion R2 documents."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature import canary_stage3b_zero_call_planner as planner
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.production_expansion_r2_stage3a_plan_r1 import (
    DOCUMENTS,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import (
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)

VERSION = "production-expansion-r2-stage3b-zero-call-plan-r1"
OUTPUT_REL = f"data/real_data/literature/11_scale_readiness/{VERSION}"
STAGE3A_REVISION = "production-expansion-r2-stage3a-completeness-execution-r1"
STAGE3A_FINAL_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-r2-stage3a-completeness-execution-r1"
)
EXTRACTION_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-r2-stage3a-extraction-r1"
)
FINAL_REPORT_SHA256 = "c3141efcc0fbb6e3a1beb06a47e0fb9100048a86ec03c230c7696f3d454b3465"
EXECUTION_REPORT_SHA256 = (
    "3ad01dbfe575ec6ce6b481692b452f48da2760f122d07571fbeb1e8393ec2005"
)
COMPLETENESS_REPORT_SHA256 = (
    "f8069e10f625039535132444b672f96c27d315bf8aac8eae01f67a8bfd328d20"
)
RESUME_PROOF_SHA256 = "6cd6c9c194b490fb3a8b7b724f21eeff93fecff45e3d5a8bf906d19aca15c901"
CANDIDATE_SNAPSHOT_SHA256 = (
    "8804b339614f4634c3adca2ebba34d104b34f706c4dee7342a55a672c03a4211"
)
BASELINE_LEDGER = {
    "billable_calls": 347,
    "input_tokens": 2_381_744,
    "output_tokens": 1_147_366,
}
EXPECTED_TYPES = {
    "sample_mention": 27,
    "formulation_fact": 45,
    "procedure_step": 48,
    "test_method": 129,
    "measurement": 156,
}
EXPECTED_STATUS = {
    "validated": 157,
    "quarantined": 159,
    "dropped": 68,
    "unmapped": 21,
}
EXPECTED_DOCS = {
    "LIT-1E9389943453": {"candidates": 2, "stage2_unresolved": 0, "orphan_measurements": 0},
    "LIT-826764186176": {"candidates": 0, "stage2_unresolved": 0, "orphan_measurements": 0},
    "LIT-AAEEF490E221": {"candidates": 81, "stage2_unresolved": 0, "orphan_measurements": 24},
    "LIT-6CE9F328EE0B": {"candidates": 233, "stage2_unresolved": 0, "orphan_measurements": 72},
    "PAT-10744598F872": {"candidates": 50, "stage2_unresolved": 0, "orphan_measurements": 18},
    "PAT-15246AEA7768": {"candidates": 39, "stage2_unresolved": 0, "orphan_measurements": 23},
}


class ExpansionStage3BPlanningError(RuntimeError):
    """A Stage 3B input, identity, dependency, or feasibility gate failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExpansionStage3BPlanningError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stage3a_dir(settings: Settings, document_id: str) -> Path:
    return (
        settings.literature_v2_stage3a_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3A_REVISION
        / "active_artifacts"
    )


def _freeze_stage2(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_literature_v2_config(settings.literature_v2_config)
    validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not validation.valid:
        raise ExpansionStage3BPlanningError("corpus manifest invalid")
    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    artifact_names = (
        "document_profile.json",
        "section_map.jsonl",
        "chunks.jsonl",
        "chunk_classification.jsonl",
        "candidate_context_packs.jsonl",
        "table_semantics.jsonl",
        "usage_report.json",
        "stage2_report.json",
        "stage2_checkpoint.json",
        "artifact_manifest.json",
        "artifact_validation.json",
    )
    for document_id in DOCUMENTS:
        root = settings.literature_v2_stage2_root / "real" / document_id
        if not validate_stage2_artifact_set(root).get("valid"):
            raise ExpansionStage3BPlanningError(f"Stage2 invalid: {document_id}")
        if (root / "run.lock").exists():
            raise ExpansionStage3BPlanningError(f"Stage2 run.lock: {document_id}")
        artifacts = _load_stage2_artifacts(root)
        frozen[document_id] = {
            "document_id": document_id,
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "artifact_sha256": {
                name: _sha(root / name)
                for name in artifact_names
                if (root / name).is_file()
            },
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "chunk_count": len(artifacts["chunks"]),
            "table_count": len(artifacts.get("table_semantics") or []),
        }
        loaded[document_id] = artifacts
    return frozen, loaded


def _freeze_inputs(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    final_root = settings.project_root / STAGE3A_FINAL_REL
    extraction_root = settings.project_root / EXTRACTION_REL
    bindings = {
        final_root / "stage3a_final_report.json": FINAL_REPORT_SHA256,
        final_root / "execution_report.json": EXECUTION_REPORT_SHA256,
        final_root / "completeness" / "completeness_report.json": (
            COMPLETENESS_REPORT_SHA256
        ),
        final_root / "stage3a_resume_proof.json": RESUME_PROOF_SHA256,
        extraction_root / "stage3a_base_candidate_snapshot.jsonl": (
            CANDIDATE_SNAPSHOT_SHA256
        ),
    }
    for path, expected_sha in bindings.items():
        if _sha(path) != expected_sha:
            raise ExpansionStage3BPlanningError(f"frozen Stage3A input changed: {path}")
    ledger_path = final_root / "canary_stage3a_r2_ledger.json"
    ledger = _json(ledger_path)
    if ledger.get("cumulative_usage") != BASELINE_LEDGER:
        raise ExpansionStage3BPlanningError("Stage3A ledger changed")
    final_report = _json(final_root / "stage3a_final_report.json")
    if final_report.get("status") != "stage3a_complete":
        raise ExpansionStage3BPlanningError("Stage3A is not complete")
    resume = _json(final_root / "stage3a_resume_proof.json")
    if not (
        resume.get("resumed") is True
        and resume.get("provider_calls_added") == 0
        and resume.get("unchanged") is True
    ):
        raise ExpansionStage3BPlanningError("Stage3A resume proof changed")

    stage2_frozen, stage2_loaded = _freeze_stage2(settings)
    all_candidates: list[dict[str, Any]] = []
    document_inputs: dict[str, Any] = {}
    coverage_gap_count = 0
    for document_id in DOCUMENTS:
        root = _stage3a_dir(settings, document_id)
        validation = validate_stage3a_artifact_set(root)
        if not validation.get("valid"):
            raise ExpansionStage3BPlanningError(f"Stage3A invalid: {document_id}")
        pointer = _json(root.parent.parent / "stage3a_active_revision.json")
        if pointer.get("active_revision") != STAGE3A_REVISION:
            raise ExpansionStage3BPlanningError(f"inactive Stage3A: {document_id}")
        candidates = _jsonl(root / "extraction_candidates.jsonl")
        issues = _jsonl(root / "extraction_issues.jsonl")
        coverage = _json(root / "extraction_coverage.json")
        report = _json(root / "stage3a_report.json")
        evidence_dispositions = _jsonl(root / "evidence_dispositions.jsonl")
        expected_doc = EXPECTED_DOCS[document_id]
        if len(candidates) != expected_doc["candidates"]:
            raise ExpansionStage3BPlanningError(
                f"candidate count changed: {document_id}"
            )
        if coverage.get("missed_evidence_ids") != []:
            raise ExpansionStage3BPlanningError(f"missed evidence: {document_id}")
        if sum(bool(row.get("stage2_context_unresolved")) for row in candidates) != 0:
            raise ExpansionStage3BPlanningError(
                f"Stage2 unresolved candidate count changed: {document_id}"
            )
        candidate_ids = [str(row["candidate_id"]) for row in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ExpansionStage3BPlanningError(f"duplicate candidate ID: {document_id}")
        all_candidates.extend(candidates)
        coverage_gap_count += sum(
            row.get("issue_code") == "coverage_gap" for row in issues
        )
        document_inputs[document_id] = {
            "source_sha256": report.get("source_hash"),
            "stage2_active_artifacts": stage2_frozen[document_id],
            "stage3a_revision": STAGE3A_REVISION,
            "stage3a_artifact_hashes": {
                name: _sha(root / name)
                for name in (
                    "extraction_candidates.jsonl",
                    "extraction_issues.jsonl",
                    "extraction_coverage.json",
                    "stage3a_report.json",
                    "stage3a_checkpoint.json",
                    "evidence_dispositions.jsonl",
                    "usage_report.json",
                    "artifact_manifest.json",
                )
            },
            "candidate_count": len(candidates),
            "issue_count": len(issues),
            "evidence_disposition_count": len(evidence_dispositions),
            "stage2_context_unresolved_candidates": 0,
            "orphan_measurement_candidates": expected_doc["orphan_measurements"],
            "schema_version": report.get("schema_version"),
            "field_dictionary_version": report.get("field_dictionary_version"),
            "locator_version": report.get("locator_version"),
        }

    if len(all_candidates) != 405:
        raise ExpansionStage3BPlanningError("aggregate candidate count changed")
    if Counter(str(row["candidate_type"]) for row in all_candidates) != Counter(
        EXPECTED_TYPES
    ):
        raise ExpansionStage3BPlanningError("candidate type counts changed")
    if Counter(str(row["validation_status"]) for row in all_candidates) != Counter(
        EXPECTED_STATUS
    ):
        raise ExpansionStage3BPlanningError("validation status counts changed")
    payloads: dict[str, str] = {}
    for row in all_candidates:
        candidate_id = str(row["candidate_id"])
        digest = planner._payload_sha(row)
        if candidate_id in payloads and payloads[candidate_id] != digest:
            raise ExpansionStage3BPlanningError("same ID has different payload")
        payloads[candidate_id] = digest
    if len(payloads) != len(all_candidates):
        raise ExpansionStage3BPlanningError("candidate IDs are not globally unique")

    completeness = _json(final_root / "completeness" / "completeness_report.json")
    terminal = Counter(
        str(row.get("terminal_status")) for row in completeness.get("units") or []
    )
    if completeness.get("unit_count") != 285 or terminal != Counter(
        {"python_covered": 256, "provider_completed": 15, "explicit_unresolved": 14}
    ):
        raise ExpansionStage3BPlanningError("completeness terminal counts changed")
    frozen = {
        "version": f"{VERSION}-input-snapshot-v1",
        "status": "frozen_zero_call",
        "stage3a_final_report_sha256": FINAL_REPORT_SHA256,
        "stage3a_execution_report_sha256": EXECUTION_REPORT_SHA256,
        "candidate_snapshot_sha256": CANDIDATE_SNAPSHOT_SHA256,
        "stage3a_ledger": BASELINE_LEDGER,
        "stage3a_ledger_sha256": _sha(ledger_path),
        "stage3a_routing_tree_sha256": planner._tree_sha(final_root / "routing"),
        "documents": document_inputs,
        "aggregate": {
            "candidate_count": 405,
            "candidate_type_counts": EXPECTED_TYPES,
            "validation_status_counts": EXPECTED_STATUS,
            "stage2_context_unresolved_candidates": 0,
            "orphan_measurement_candidates": 137,
            "candidate_id_unique": True,
            "same_id_different_payload": 0,
            "completeness_units": 285,
            "python_covered_units": 256,
            "provider_completed_units": 15,
            "explicit_unresolved_units": 14,
            "missed_evidence": 0,
            "coverage_gaps_carried_review_only": coverage_gap_count,
        },
        "output_exhausted_handoff": {
            "count": 5,
            "policy": "unresolved_for_review_no_retry_no_reasoning_content",
            "reasoning_content_used": False,
        },
        "stage2_frozen_sha256": planner._payload_sha(stage2_frozen),
    }
    return frozen, {"candidates": all_candidates, "stage2": stage2_loaded}


def _configure() -> None:
    planner.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REL": OUTPUT_REL,
            "STAGE3A_REVISION": STAGE3A_REVISION,
            "STAGE3A_FINAL_REL": STAGE3A_FINAL_REL,
            "FINAL_REPORT_SHA256": FINAL_REPORT_SHA256,
            "BASE_SNAPSHOT_SHA256": CANDIDATE_SNAPSHOT_SHA256,
            "BASELINE_LEDGER": BASELINE_LEDGER,
            "EXPECTED_TYPES": EXPECTED_TYPES,
            "EXPECTED_STATUS": EXPECTED_STATUS,
            "EXPECTED_DOCS": EXPECTED_DOCS,
            "DOCUMENT_ORDER": DOCUMENTS,
            "_freeze_inputs": _freeze_inputs,
        }
    )


def plan() -> dict[str, Any]:
    settings = Settings()
    _configure()
    result = planner.plan(settings)
    root = settings.project_root / OUTPUT_REL
    feasibility = _json(root / "stage3b_output_feasibility.json")
    contracts = cast(list[dict[str, Any]], feasibility["contracts"])
    request_set_sha = canonical_request_payload_hash(
        [row["canonical_request_sha256"] for row in contracts]
    )
    execution_unit_set_sha = canonical_request_payload_hash(
        [row["pack_id"] for row in contracts]
    )
    manifest = {
        "version": f"{VERSION}-executor-request-set-v1",
        "status": "awaiting_explicit_request_set_approval",
        "relation_packs_sha256": result["relation_packs_sha256"],
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "request_count": len(contracts),
        "request_sha256": [row["canonical_request_sha256"] for row in contracts],
        "cache_keys_unique": len({row["cache_key"] for row in contracts})
        == len(contracts),
        "provider_calls_added": 0,
    }
    manifest_sha = planner._write_once(
        root / "stage3b_executor_request_set_manifest.json",
        planner._canonical_bytes(manifest),
    )
    report = {
        "version": f"{VERSION}-report-v1",
        **result,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "request_set_manifest_sha256": manifest_sha,
        "provider_calls_added": 0,
        "stage3b_execution_started": False,
    }
    report_sha = planner._write_once(
        root / "production_expansion_r2_stage3b_plan_report.json",
        planner._canonical_bytes(report),
    )
    return {**report, "production_plan_report_sha256": report_sha}


def main() -> int:
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
