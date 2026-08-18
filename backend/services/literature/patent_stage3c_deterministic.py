"""Zero-provider deterministic Stage 3C for the approved patent pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from backend.domain.literature_stage3c import (
    NormalizationRecord,
    Stage3CArtifactMetadata,
    Stage3CReport,
    Stage3CUsageReport,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.unified_extraction_schemas import (
    NormalizationStatus,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set

DOCUMENT_ID = "PAT-666252D84970"
REVISION_NAME = "patent-stage3c-deterministic-r1"
EXECUTION_VERSION = "patent-stage3c-deterministic-v1"
EXPECTED_LEDGER = {
    "provider_calls": 49,
    "input_tokens": 445_273,
    "output_tokens": 233_771,
}
EXPECTED_COUNTS = {
    "samples": 18,
    "experiment_series": 1,
    "formulation_facts": 8,
    "test_methods": 3,
    "procedure_steps": 0,
    "measurements": 0,
}
INHERITANCE_EVIDENCE_ID = "EVD-8A6EF611E8FD2DDBA6B9"


class PatentStage3CError(RuntimeError):
    """Fail-closed patent Stage 3C execution error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _atomic_jsonl(path: Path, rows: list[Any]) -> None:
    rendered = b"".join(
        (
            json.dumps(
                row.model_dump(mode="json") if hasattr(row, "model_dump") else row,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )
    _atomic_bytes(path, rendered)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _paths(root: Path) -> dict[str, Path]:
    stage3b_root = root / "data/real_data/literature/05_stage3b/documents/real" / DOCUMENT_ID
    stage3b_revision = stage3b_root / "revisions/patent-stage3b-execution-r1"
    stage3c_root = root / "data/real_data/literature/07_stage3c/documents/real" / DOCUMENT_ID
    return {
        "stage3b_root": stage3b_root,
        "stage3b": stage3b_revision / "active_artifacts",
        "stage3b_pointer": stage3b_root / "stage3b_active_revision.json",
        "ledger": root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / DOCUMENT_ID
        / "billable_budget_ledger.json",
        "routing": stage3b_revision.parent / "routing_usage.csv",
        "stage3c_root": stage3c_root,
        "output": stage3c_root / "revisions" / REVISION_NAME,
        "pointer": stage3c_root / "stage3c_active_revision.json",
    }


def _package_counts(package: Any) -> dict[str, int]:
    return {
        "samples": len(package.samples),
        "experiment_series": len(package.experiment_series),
        "formulation_facts": len(package.formulation_facts),
        "test_methods": len(package.test_methods),
        "procedure_steps": sum(len(p.steps) for p in package.procedures),
        "measurements": len(package.measurements),
    }


def _freeze_input(paths: dict[str, Path]) -> tuple[Any, dict[str, Any]]:
    if (
        paths["stage3b"].resolve()
        != (
            paths["stage3b_root"] / "revisions/patent-stage3b-execution-r1/active_artifacts"
        ).resolve()
    ):
        raise PatentStage3CError("Stage 3B input is not the approved active revision")
    validation = validate_stage3b_artifact_set(paths["stage3b"])
    if not validation.get("valid"):
        raise PatentStage3CError(f"Stage 3B invalid: {validation}")
    pointer = json.loads(paths["stage3b_pointer"].read_text(encoding="utf-8"))
    if pointer.get("revision") != "patent-stage3b-execution-r1":
        raise PatentStage3CError("Stage 3B active pointer revision mismatch")
    ledger = json.loads(paths["ledger"].read_text(encoding="utf-8"))
    for key, expected in EXPECTED_LEDGER.items():
        if int(ledger.get(key, -1)) != expected:
            raise PatentStage3CError(f"ledger {key}: {ledger.get(key)} != {expected}")
    active_files = sorted(path for path in paths["stage3b"].iterdir() if path.is_file())
    if len(active_files) != 9:
        raise PatentStage3CError(f"expected 9 active Stage 3B artifacts, found {len(active_files)}")
    active_hashes = {path.name: _sha(path) for path in active_files}
    if active_hashes != pointer.get("active_artifact_hashes"):
        raise PatentStage3CError("Stage 3B pointer artifact hashes differ")
    package = document_package_from_canonical_payload(
        json.loads(
            (paths["stage3b"] / "resolved_document_package.json").read_text(encoding="utf-8")
        )
    )
    counts = _package_counts(package)
    if counts != EXPECTED_COUNTS:
        raise PatentStage3CError(f"formal counts: {counts} != {EXPECTED_COUNTS}")
    report = json.loads((paths["stage3b"] / "stage3b_report.json").read_text(encoding="utf-8"))
    resolutions = _read_jsonl(paths["stage3b"] / "candidate_resolution.jsonl")
    unresolved_procedures = [
        row
        for row in resolutions
        if row.get("candidate_type") == "procedure_step" and row.get("status") == "unresolved"
    ]
    if len(unresolved_procedures) != 26:
        raise PatentStage3CError("unresolved Procedure assignment count is not 26")
    safety = {
        "formal_measurement_orphan": int(report.get("orphan_measurement_count", -1)),
        "claims_promoted": len(package.literature_claims),
        "missing_table_measurement_promoted": len(package.measurements),
        "dropped_dependency_revived": sum(
            bool((row.get("details") or {}).get("dropped_dependency_revived"))
            for row in resolutions
        ),
    }
    if safety != {
        "formal_measurement_orphan": 0,
        "claims_promoted": 0,
        "missing_table_measurement_promoted": 0,
        "dropped_dependency_revived": 0,
    }:
        raise PatentStage3CError(f"Stage 3B safety gate failed: {safety}")
    manifest = {
        "version": "patent-stage3c-input-snapshot-v1",
        "document_id": DOCUMENT_ID,
        "active_stage3b_revision": pointer["revision"],
        "active_stage3b_artifacts": active_hashes,
        "active_revision_pointer_sha256": _sha(paths["stage3b_pointer"]),
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_log_sha256": _sha(paths["routing"]),
        "ledger": EXPECTED_LEDGER,
        "formal_counts": counts,
        "unresolved_procedure_assignments": 26,
        "safety_counts": safety,
        "source_hash": report["source_hash"],
        "schema_version": report["schema_version"],
        "field_dictionary_version": report["field_dictionary_version"],
        "locator_version": report["locator_version"],
    }
    manifest["input_snapshot_sha256"] = hashlib.sha256(_canonical_bytes(manifest)).hexdigest()
    return package, manifest


def _assessment(package: Any) -> list[dict[str, Any]]:
    facts_by_sample: dict[str, list[str]] = {}
    for fact in package.formulation_facts:
        facts_by_sample.setdefault(fact.sample_id, []).append(fact.fact_id)
    rows: list[dict[str, Any]] = []
    for sample in package.samples:
        fact_ids = sorted(facts_by_sample.get(sample.sample_id, []))
        if fact_ids:
            status = "not_computable"
            reason = "insufficient_formulation_inputs"
            detail = "No complete equivalent-weight/functionality/value-basis input set."
        else:
            status = "not_applicable"
            reason = "not_applicable"
            detail = "No formal formulation inputs are assigned to this sample."
        rows.append(
            {
                "assessment_id": f"DFA-{sample.sample_id.removeprefix('SMP-')}",
                "document_id": DOCUMENT_ID,
                "sample_id": sample.sample_id,
                "feature_family": "formulation_derived_chemistry",
                "status": status,
                "reason_code": reason,
                "input_ids": fact_ids,
                "evidence_ids": sorted(
                    {
                        evidence_id
                        for fact in package.formulation_facts
                        if fact.fact_id in fact_ids
                        for evidence_id in fact.evidence_ids
                    }
                ),
                "detail": detail,
            }
        )
    rows.append(
        {
            "assessment_id": "DFA-DOCUMENT-ORDERED-PROCEDURE",
            "document_id": DOCUMENT_ID,
            "sample_id": None,
            "feature_family": "ordered_process_timing",
            "status": "not_computable",
            "reason_code": "missing_ordered_procedure",
            "input_ids": [],
            "evidence_ids": [],
            "detail": (
                "No formal ordered ProcedureStep is available; 26 assignment "
                "candidates remain unresolved, so Tr1/Tr2/Tr3 were not generated."
            ),
        }
    )
    return rows


def _checkpoint(output: Path, input_sha: str) -> dict[str, Any]:
    excluded = {
        "stage3c_checkpoint.json",
        "stage3c_active_manifest.json",
        "artifact_manifest.json",
    }
    artifacts = {
        path.name: {
            "sha256": _sha(path),
            "bytes": path.stat().st_size,
        }
        for path in sorted(output.iterdir())
        if path.is_file() and path.name not in excluded
    }
    return {
        "version": "patent-stage3c-checkpoint-v1",
        "document_id": DOCUMENT_ID,
        "revision": REVISION_NAME,
        "status": "valid",
        "input_snapshot_sha256": input_sha,
        "provider_calls": 0,
        "artifacts": artifacts,
    }


def validate_patent_stage3c(output: Path) -> dict[str, Any]:
    base = validate_stage3c_artifact_set(output)
    issues = list(base.get("issues") or [])
    required = {
        "normalization_report.json",
        "derived_feature_assessment.jsonl",
        "derived_feature_trace_audit.json",
        "scale_readiness_report.json",
        "stage3c_checkpoint.json",
        "artifact_manifest.json",
        "stage3c_input_snapshot_manifest.json",
    }
    issues.extend(
        f"missing patent Stage3C artifact: {name}"
        for name in sorted(required)
        if not (output / name).is_file()
    )
    if not issues:
        package = json.loads(
            (output / "normalized_document_package.json").read_text(encoding="utf-8")
        )
        report = json.loads((output / "stage3c_report.json").read_text(encoding="utf-8"))
        trace = json.loads(
            (output / "derived_feature_trace_audit.json").read_text(encoding="utf-8")
        )
        if len(package.get("derived_features") or []) != 0:
            issues.append("formal DerivedFeature count must be zero")
        if report.get("derived_feature_counts", {}).get("computed") != 0:
            issues.append("computed DerivedFeature count must be zero")
        if not trace.get("valid"):
            issues.extend(trace.get("issues") or ["derived trace audit invalid"])
    return {"valid": not issues, "status": "valid" if not issues else "corrupt", "issues": issues}


def run(*, resume: bool = False) -> dict[str, Any]:
    paths = _paths(_root())
    package, manifest = _freeze_input(paths)
    output = paths["output"]
    checkpoint_path = output / "stage3c_checkpoint.json"
    if resume:
        if not checkpoint_path.is_file():
            raise PatentStage3CError("cannot resume without Stage 3C checkpoint")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        if checkpoint.get("input_snapshot_sha256") != manifest["input_snapshot_sha256"]:
            raise PatentStage3CError("resume input snapshot mismatch")
        for filename, entry in checkpoint.get("artifacts", {}).items():
            if _sha(output / filename) != entry["sha256"]:
                raise PatentStage3CError(f"resume artifact mismatch: {filename}")
        validation = validate_patent_stage3c(output)
        if not validation["valid"]:
            raise PatentStage3CError(f"resume validation failed: {validation}")
        return {
            "status": "valid",
            "resumed": True,
            "provider_calls": 0,
            "input_snapshot_sha256": manifest["input_snapshot_sha256"],
            "checkpoint_sha256": _sha(checkpoint_path),
            "artifact_hashes": checkpoint["artifacts"],
            "validation": validation,
        }
    if output.exists() and any(output.iterdir()):
        raise PatentStage3CError("write-once Stage 3C revision already exists")
    output.mkdir(parents=True, exist_ok=True)
    _atomic_json(output / "stage3c_input_snapshot_manifest.json", manifest)

    inherited = [fact for fact in package.formulation_facts if fact.fact_id.startswith("INH-")]
    if len(inherited) != 4:
        raise PatentStage3CError("expected four inherited FormulationFacts")
    if any(INHERITANCE_EVIDENCE_ID not in fact.evidence_ids for fact in inherited):
        raise PatentStage3CError("inherited fact provenance is incomplete")
    records: list[NormalizationRecord] = []
    normalized_facts = []
    dispositions: list[dict[str, Any]] = []
    for fact in package.formulation_facts:
        normalized = fact.model_copy(
            update={
                "normalized_value": fact.raw_value,
                "normalized_unit": fact.raw_unit,
                "normalization_status": NormalizationStatus.NORMALIZED,
            }
        )
        normalized_facts.append(normalized)
        record = NormalizationRecord(
            normalization_id=f"NORM-{fact.fact_id}",
            document_id=DOCUMENT_ID,
            entity_type="formulation_fact",
            entity_id=fact.fact_id,
            sample_id=fact.sample_id,
            canonical_field_code=fact.canonical_field_code,
            raw_value=fact.raw_value,
            raw_unit=fact.raw_unit,
            value_basis=fact.value_basis,
            normalized_value=fact.raw_value,
            normalized_unit=fact.raw_unit,
            normalized_basis=fact.value_basis,
            rule_version="patent-stage3c-identity-normalization-v1",
            lineage_input_ids=[fact.fact_id],
            warnings=[],
            status="identity",
        )
        records.append(record)
        dispositions.append(
            {
                "fact_id": fact.fact_id,
                "sample_id": fact.sample_id,
                "fact_kind": "inherited" if fact.fact_id.startswith("INH-") else "source",
                "raw_value": fact.raw_value,
                "raw_unit": fact.raw_unit,
                "value_basis": fact.value_basis.value,
                "disposition": "identity",
                "provenance_complete": bool(fact.evidence_ids)
                and (
                    not fact.fact_id.startswith("INH-")
                    or INHERITANCE_EVIDENCE_ID in fact.evidence_ids
                ),
                "evidence_ids": list(fact.evidence_ids),
            }
        )
    normalized_package = package.model_copy(
        deep=True,
        update={"formulation_facts": normalized_facts, "derived_features": []},
    )
    assessment = _assessment(normalized_package)
    assessment_counts = Counter(row["status"] for row in assessment)
    reason_counts = Counter(row["reason_code"] for row in assessment)
    stage3b_report = json.loads(
        (paths["stage3b"] / "stage3b_report.json").read_text(encoding="utf-8")
    )
    metadata = Stage3CArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=stage3b_report["source_hash"],
        stage3b_artifact_version=stage3b_report["artifact_version"],
        prompt_versions={},
        routing_policy_version=stage3b_report["routing_policy_version"],
        provider_provenance=ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
        patent_inheritance_status=stage3b_report["patent_inheritance_status"],
    )
    report = Stage3CReport(
        **metadata.model_dump(),
        status="normalized",
        measurement_count_before_dedupe=0,
        measurement_count_after_dedupe=0,
        plus_minus_pairs_merged=0,
        slash_dispositions={},
        normalization_counts={
            "records": 8,
            "identity": 8,
            "normalized": 0,
            "not_normalizable": 0,
            "failed": 0,
        },
        derived_feature_counts={
            "total": len(assessment),
            "computed": 0,
            "not_computable": assessment_counts["not_computable"],
            "not_applicable": assessment_counts["not_applicable"],
            "unresolved": 0,
            "quarantined": 0,
        },
        not_computable_counts=dict(sorted(reason_counts.items())),
        formal_counts={**EXPECTED_COUNTS, "derived_features": 0},
        journal_relation_path_validated=False,
        warnings=[
            "Computed DerivedFeature count is zero by complete-input gate.",
            "S7 override remains unresolved and was not materialized.",
            "Twenty-six ProcedureStep assignments remain unresolved.",
        ],
        errors=[],
    )
    usage = Stage3CUsageReport(**metadata.model_dump())
    trace_audit = {
        "version": "patent-derived-feature-trace-audit-v1",
        "document_id": DOCUMENT_ID,
        "valid": True,
        "computed_count": 0,
        "stale_trace_count": 0,
        "template_feature_count": 0,
        "ordered_procedure_feature_count": 0,
        "issues": [],
    }
    scale = {
        "version": "patent-stage3c-scale-readiness-v1",
        "document_id": DOCUMENT_ID,
        "stage3b_input_snapshot_sha256": manifest["input_snapshot_sha256"],
        "funnel": {
            "stage3b_formal": EXPECTED_COUNTS,
            "stage3c_normalized_formulation_facts": 8,
            "stage3c_formal_derived_features": 0,
        },
        "normalization": {"identity": 8, "converted": 0, "skipped": 0, "failed": 0},
        "inheritance": {
            "inherited_fact_count": 4,
            "provenance_complete_count": 4,
            "unresolved_override_count": 1,
        },
        "derived_feature_assessment": {
            "computed": 0,
            "not_computable": assessment_counts["not_computable"],
            "not_applicable": assessment_counts["not_applicable"],
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "unresolved_procedure_assignments": 26,
        "formal_measurement_orphan": 0,
        "expansion_caveat": (
            "No formal measurements or ordered procedures survived Stage 3B; "
            "the patent requires manual procedure assignment and table-cell recovery."
        ),
    }
    normalization_report = {
        "version": "patent-stage3c-normalization-report-v1",
        "document_id": DOCUMENT_ID,
        "facts": dispositions,
        "counts": {"identity": 8, "inherited": 4, "source": 4},
        "raw_values_preserved": True,
        "value_basis_preserved": True,
        "s7_override_status": "unresolved",
    }
    standard_files: dict[str, Any] = {
        "measurement_uncertainty_audit.jsonl": [],
        "slash_expression_disposition.jsonl": [],
        "normalization_records.jsonl": records,
        "normalization_issues.jsonl": [],
        "derived_features.jsonl": [],
        "derived_feature_assessment.jsonl": assessment,
    }
    for filename, rows in standard_files.items():
        _atomic_jsonl(output / filename, rows)
    _atomic_json(
        output / "normalized_document_package.json",
        canonical_document_package_payload(normalized_package),
    )
    _atomic_json(output / "normalization_report.json", normalization_report)
    _atomic_json(output / "derived_feature_trace_audit.json", trace_audit)
    _atomic_json(output / "scale_readiness_report.json", scale)
    _atomic_json(output / "usage_report.json", usage.model_dump(mode="json"))
    _atomic_json(output / "stage3c_report.json", report.model_dump(mode="json"))
    active_manifest = {
        "version": "patent-stage3c-active-manifest-v1",
        "document_id": DOCUMENT_ID,
        "revision": REVISION_NAME,
        "status": "active",
        "dependency_status": "bound_to_patent_stage3b_execution_r1",
        "input_snapshot_sha256": manifest["input_snapshot_sha256"],
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _atomic_json(output / "stage3c_active_manifest.json", active_manifest)
    checkpoint = _checkpoint(output, manifest["input_snapshot_sha256"])
    _atomic_json(checkpoint_path, checkpoint)
    artifact_manifest = {
        "version": "patent-stage3c-artifact-manifest-v1",
        "document_id": DOCUMENT_ID,
        "revision": REVISION_NAME,
        "checkpoint_sha256": _sha(checkpoint_path),
        "artifacts": checkpoint["artifacts"],
    }
    _atomic_json(output / "artifact_manifest.json", artifact_manifest)
    validation = validate_patent_stage3c(output)
    if not validation["valid"]:
        raise PatentStage3CError(f"Stage 3C validation failed: {validation}")
    pointer = {
        "version": "stage3c-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "revision": REVISION_NAME,
        "relative_path": f"revisions/{REVISION_NAME}",
        "checkpoint_sha256": _sha(checkpoint_path),
        "stage3c_report_sha256": _sha(output / "stage3c_report.json"),
        "input_snapshot_sha256": manifest["input_snapshot_sha256"],
        "legacy_root_status": "inactive_stale",
    }
    if paths["pointer"].exists():
        existing = json.loads(paths["pointer"].read_text(encoding="utf-8"))
        if existing != pointer:
            raise PatentStage3CError("write-once active pointer differs")
    else:
        _atomic_json(paths["pointer"], pointer)
    return {
        "status": "valid",
        "resumed": False,
        "provider_calls": 0,
        "output_dir": str(output),
        "input_snapshot_sha256": manifest["input_snapshot_sha256"],
        "checkpoint_sha256": _sha(checkpoint_path),
        "stage3c_report_sha256": _sha(output / "stage3c_report.json"),
        "artifact_hashes": checkpoint["artifacts"],
        "validation": validation,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", default=DOCUMENT_ID)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    if args.document_id != DOCUMENT_ID:
        raise PatentStage3CError(f"executor is bound only to {DOCUMENT_ID}")
    result = run(resume=args.resume)
    rendered = (
        json.dumps(result, ensure_ascii=False, sort_keys=True)
        if args.json_output
        else json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2)
    )
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
