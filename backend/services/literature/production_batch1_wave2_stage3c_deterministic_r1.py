"""Zero-provider deterministic Stage 3C closure for Production Batch 1 Wave 2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3c import (
    Stage3CArtifactMetadata,
    Stage3CReport,
    Stage3CUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _atomic,
    _bytes,
    _tree_hash,
    _write_jsonl_once,
    _write_once,
)
from backend.services.literature.production_batch1_wave1_lit839_stage3c_deterministic_r1 import (
    _json,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_pipeline import (
    STAGE3C_PROMPT_VERSIONS,
    validate_stage3c_artifact_set,
)

VERSION = "production-batch1-wave2-stage3c-deterministic-r1"
STAGE3B_REVISION = "production-batch1-wave2-stage3b-deterministic-r2"
LEDGER = {"billable_calls": 371, "input_tokens": 3_574_075, "output_tokens": 730_205}


def _paths(settings: Settings, document_id: str) -> tuple[Path, Path, Path]:
    stage3b = (
        settings.literature_v2_stage3b_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3B_REVISION
        / "active_artifacts"
    )
    active = (
        settings.literature_v2_stage3c_root
        / "real"
        / document_id
        / "revisions"
        / VERSION
        / "active_artifacts"
    )
    audit = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
        / "documents"
        / document_id
    )
    return stage3b, active, audit


def _run_document(settings: Settings, document_id: str) -> dict[str, Any]:
    stage3b, active, audit = _paths(settings, document_id)
    validation3b = validate_stage3b_artifact_set(stage3b)
    if not validation3b.get("valid"):
        raise Wave2Stage2Error(f"Stage3B invalid: {document_id}")
    package = document_package_from_canonical_payload(
        json.loads((stage3b / "resolved_document_package.json").read_text(encoding="utf-8"))
    )
    report3b = _json(stage3b / "stage3b_report.json")
    counts = {
        "samples": len(package.samples),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": sum(len(item.steps) for item in package.procedures),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "derived_features": 0,
    }
    metadata = Stage3CArtifactMetadata(
        document_id=document_id,
        source_hash=str(report3b["source_hash"]),
        stage3b_artifact_version=str(report3b["artifact_version"]),
        prompt_versions=STAGE3C_PROMPT_VERSIONS,
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
        patent_inheritance_status=str(
            report3b.get("patent_inheritance_status") or "not_applicable"
        ),
    )
    active.mkdir(parents=True, exist_ok=True)
    canonical_package = canonical_document_package_payload(package)
    canonical_package["derived_features"] = []
    normalization_rows = [
        {
            "measurement_id": item.measurement_id,
            "document_id": document_id,
            "disposition": "identity_preserved",
            "raw_value": item.raw_value,
            "raw_unit": item.raw_unit,
            "normalized_value": item.normalized_value,
            "normalized_unit": item.normalized_unit,
            "formula": None,
            "input_ids": [item.measurement_id],
            "evidence_ids": list(item.evidence_ids),
            "policy": "exact-unit-whitelist-only-v1",
        }
        for item in package.measurements
    ]
    reason_codes = [
        "missing_ordered_procedure",
        "insufficient_formulation_inputs",
        *([] if package.measurements else ["missing_measurement"]),
    ]
    assessment = {
        "assessment_id": f"DFA-{document_id}",
        "document_id": document_id,
        "sample_id": None,
        "status": "not_computable" if package.formulation_facts else "not_applicable",
        "reason_codes": reason_codes,
        "input_ids": [],
        "formula": None,
        "evidence_ids": [],
        "template_generated": False,
    }
    usage = Stage3CUsageReport(**metadata.model_dump())
    report = Stage3CReport(
        **metadata.model_dump(),
        status="normalized",
        measurement_count_before_dedupe=len(package.measurements),
        measurement_count_after_dedupe=len(package.measurements),
        plus_minus_pairs_merged=0,
        slash_dispositions={},
        normalization_counts={
            "records": len(normalization_rows),
            "identity": len(normalization_rows),
            "normalized": 0,
            "not_normalizable": 0,
        },
        derived_feature_counts={"total": 0, "computed": 0, "not_computable": 1},
        not_computable_counts={code: 1 for code in reason_codes},
        formal_counts=counts,
        journal_relation_path_validated=not document_id.startswith("PAT-"),
        warnings=[
            "No complete formula plus ordered procedure trace supports a formal DerivedFeature."
        ],
        errors=[],
    )
    frozen = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": document_id,
        "active_stage3b_revision": STAGE3B_REVISION,
        "stage3b_package_sha256": canonical_request_payload_hash(
            json.loads((stage3b / "resolved_document_package.json").read_text(encoding="utf-8"))
        ),
        "stage3b_report_sha256": canonical_request_payload_hash(report3b),
        "ledger": LEDGER,
        "formal_counts": counts,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    frozen["input_freeze_sha256"] = canonical_request_payload_hash(frozen)
    _write_jsonl_once(active / "measurement_uncertainty_audit.jsonl", [])
    _write_jsonl_once(active / "slash_expression_disposition.jsonl", [])
    _write_jsonl_once(active / "normalization_records.jsonl", normalization_rows)
    _write_jsonl_once(active / "derived_features.jsonl", [])
    _write_jsonl_once(active / "derived_feature_assessment.jsonl", [assessment])
    _write_once(
        active / "derived_feature_trace_audit.json",
        {
            "computed": 0,
            "not_computable": 1,
            "not_applicable": int(assessment["status"] == "not_applicable"),
            "stale_trace_count": 0,
            "template_generated_count": 0,
            "all_computed_traces_complete": True,
        },
    )
    _write_once(active / "normalized_document_package.json", canonical_package)
    _write_once(active / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(active / "stage3c_report.json", report.model_dump(mode="json"))
    _write_once(active / "stage3c_input_snapshot_manifest.json", frozen)
    quarantined_measurements = sum(
        1
        for row in (stage3b / "candidate_resolution.jsonl").read_text(encoding="utf-8").splitlines()
        if row.strip()
        and json.loads(row).get("candidate_type") == "measurement"
        and json.loads(row).get("status") == "quarantined"
    )
    _write_once(
        active / "scale_readiness_report.json",
        {
            "version": f"{VERSION}-scale-readiness-v1",
            "document_id": document_id,
            "formal_counts": counts,
            "formal_measurement_orphan": 0,
            "quarantined_measurements": quarantined_measurements,
            "computed_derived_features": 0,
            "quantitative_extraction_ready": bool(package.measurements),
            "human_review_required": True,
            "recommended_next_action": "review unresolved dependency assignments",
        },
    )
    tracked = {
        path.name: {
            "sha256": canonical_request_payload_hash(path.read_text(encoding="utf-8")),
            "size_bytes": path.stat().st_size,
        }
        for path in sorted(active.iterdir())
        if path.is_file()
    }
    _write_once(
        active / "stage3c_checkpoint.json",
        {
            "version": f"{VERSION}-checkpoint-v1",
            "document_id": document_id,
            "completed": True,
            "fingerprint": canonical_request_payload_hash({"frozen": frozen, "artifacts": tracked}),
            "artifacts": tracked,
            "ledger": LEDGER,
            "provider_calls": 0,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
        },
    )
    _write_once(
        active / "artifact_manifest.json",
        {
            "version": f"{VERSION}-artifact-manifest-v1",
            "document_id": document_id,
            "revision": VERSION,
            "files": {
                path.name: canonical_request_payload_hash(path.read_text(encoding="utf-8"))
                for path in sorted(active.iterdir())
                if path.is_file() and path.name != "artifact_manifest.json"
            },
        },
    )
    validation = validate_stage3c_artifact_set(active)
    _write_once(active / "artifact_validation.json", validation)
    if not validation.get("valid"):
        raise Wave2Stage2Error(f"Stage3C invalid {document_id}: {validation}")
    pointer = {
        "version": "stage3c-active-revision-pointer-v1",
        "document_id": document_id,
        "status": "active",
        "active_revision": VERSION,
        "relative_path": f"revisions/{VERSION}/active_artifacts",
    }
    pointer_path = active.parents[2] / "stage3c_active_revision.json"
    if not pointer_path.exists() or pointer_path.read_bytes() != _bytes(pointer):
        _atomic(pointer_path, _bytes(pointer))
    audit.mkdir(parents=True, exist_ok=True)
    result = {
        "document_id": document_id,
        "status": "valid",
        "formal_counts": counts,
        "normalization_records": len(normalization_rows),
        "derived_computed": 0,
        "provider_calls_added": 0,
        "validator": validation,
        "artifact_set_sha256": _tree_hash(active),
    }
    _write_once(audit / "closure_report.json", result)
    return result


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    root = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    root.mkdir(parents=True, exist_ok=True)
    if resume_only:
        report = _json(root / "closure_report.json")
        before = {doc: row["artifact_set_sha256"] for doc, row in report["documents"].items()}
        after: dict[str, str] = {}
        for document_id in DOCUMENTS:
            stage3b, active, _ = _paths(settings, document_id)
            if not validate_stage3b_artifact_set(stage3b).get("valid"):
                raise Wave2Stage2Error(f"Stage3B changed: {document_id}")
            if not validate_stage3c_artifact_set(active).get("valid"):
                raise Wave2Stage2Error(f"Stage3C resume invalid: {document_id}")
            after[document_id] = _tree_hash(active)
        if before != after:
            raise Wave2Stage2Error("Stage3C artifacts changed during resume")
        proof = {
            "version": VERSION,
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_before": LEDGER,
            "ledger_after": LEDGER,
            "artifact_set_sha256_before": before,
            "artifact_set_sha256_after": after,
        }
        _write_once(root / "resume_proof.json", proof)
        return proof
    documents = {document_id: _run_document(settings, document_id) for document_id in DOCUMENTS}
    report = {
        "version": VERSION,
        "status": "valid",
        "documents": documents,
        "provider_calls_added": 0,
        "ledger_before": LEDGER,
        "ledger_after": LEDGER,
        "next_gate": "Stage4A workbook export",
    }
    _write_once(root / "closure_report.json", report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
