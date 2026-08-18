"""Document-bound, zero-provider Stage 3C execution.

This module is intentionally a thin deterministic orchestration layer over the
existing Stage 3C normalization, measurement-dedupe, and DerivedFeature
foundation.  It exists to bind a write-once revision to an explicitly approved
Stage 3B artifact set without mutating the legacy Stage 3C directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_stage3c import (
    Stage3CArtifactMetadata,
    Stage3CReport,
    Stage3CUsageReport,
    UnitBasisProposal,
)
from backend.domain.literature_v2 import ArtifactExecutionProvenance
from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage3c_measurement_dedupe import (
    audit_and_dedupe_measurements,
    audit_summary,
)
from backend.services.literature.stage3c_pipeline import (
    STAGE3C_PROMPT_VERSIONS,
    _apply_unit_normalization,
    _normalize_measurements,
    validate_stage3c_artifact_set,
)

DOCUMENT_ID = "THS-EF260825E03E"
APPROVED_REPORT_SHA256 = (
    "49cf5642f4c21032408722abf0cf86cd9a6ac5b1d0b685a303131fcb6e62c522"
)
APPROVED_CHECKPOINT_SHA256 = (
    "8e64f296510075c57e243cd13cedd206209b7089ebbe244787926c51baee6f8a"
)
APPROVED_LEDGER_SHA256 = (
    "5a9a45d13d6c4acafd9f415052c49d7a7c692bf899e8b11733c50a4e1732168b"
)
APPROVED_SOURCE_SNAPSHOT_SHA256 = (
    "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
)
REVISION_NAME = "stage3c-deterministic-r1"
EXECUTION_VERSION = "stage3c-deterministic-revision-v1"
EXPECTED_COUNTS = {
    "samples": 37,
    "formulation_facts": 129,
    "procedure_steps": 11,
    "test_methods": 49,
    "measurements": 16,
    "experiment_series": 2,
}
EXPECTED_DISPOSITIONS = {
    "unresolved": 19,
    "quarantined": 256,
    "dropped": 87,
}


class DeterministicStage3CError(RuntimeError):
    """Fail-closed deterministic Stage 3C error."""


def _project_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _atomic_jsonl(path: Path, rows: list[Any]) -> None:
    rendered: list[bytes] = []
    for row in rows:
        if hasattr(row, "model_dump"):
            row = row.model_dump(mode="json")
        rendered.append(
            (
                json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            ).encode("utf-8")
        )
    _atomic_bytes(path, b"".join(rendered))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(project_root: Path) -> dict[str, Path]:
    stage3a = (
        project_root
        / "data/real_data/literature/04_stage3a/documents/real"
        / DOCUMENT_ID
    )
    stage3b_run = (
        project_root
        / "data/real_data/literature/05_stage3b/documents/real"
        / DOCUMENT_ID
        / "revisions/stage3b-run-r4"
    )
    stage3b = stage3b_run / "active_artifacts_revision2"
    stage3c_root = (
        project_root
        / "data/real_data/literature/07_stage3c/documents/real"
        / DOCUMENT_ID
    )
    return {
        "stage3a": stage3a,
        "stage3b_run": stage3b_run,
        "stage3b": stage3b,
        "stage3c_root": stage3c_root,
        "output": stage3c_root / "revisions" / REVISION_NAME,
        "report": stage3b_run
        / "stage3b_r4_consolidated_reconciliation_report_revision2.json",
        "checkpoint": stage3b_run / "stage3b_r4_final_checkpoint_revision2.json",
        "ledger": project_root
        / "data/real_data/literature/10_stage4b1/documents/real"
        / DOCUMENT_ID
        / "billable_budget_ledger.json",
        "source_snapshot": stage3a / "stage3a_audit_input_snapshot.jsonl",
    }


def _count_package(package: Any) -> dict[str, int]:
    return {
        "samples": len(package.samples),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": sum(len(p.steps) for p in package.procedures),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "experiment_series": len(package.experiment_series),
    }


def _freeze_inputs(paths: dict[str, Path]) -> dict[str, Any]:
    sha_gates = {
        "active_report_sha256": (_sha(paths["report"]), APPROVED_REPORT_SHA256),
        "final_checkpoint_sha256": (
            _sha(paths["checkpoint"]),
            APPROVED_CHECKPOINT_SHA256,
        ),
        "ledger_sha256": (_sha(paths["ledger"]), APPROVED_LEDGER_SHA256),
        "immutable_source_snapshot_sha256": (
            _sha(paths["source_snapshot"]),
            APPROVED_SOURCE_SNAPSHOT_SHA256,
        ),
    }
    mismatches = [
        f"{name}: {actual} != {expected}"
        for name, (actual, expected) in sha_gates.items()
        if actual != expected
    ]
    if paths["stage3b"].name != "active_artifacts_revision2":
        mismatches.append("Stage 3B input is not active_artifacts_revision2")
    validation = validate_stage3b_artifact_set(paths["stage3b"])
    if not validation.get("valid"):
        mismatches.extend(str(issue) for issue in validation.get("issues") or [])

    package = document_package_from_canonical_payload(
        json.loads(
            (paths["stage3b"] / "resolved_document_package.json").read_text(
                encoding="utf-8"
            )
        )
    )
    actual_counts = _count_package(package)
    if actual_counts != EXPECTED_COUNTS:
        mismatches.append(f"formal counts: {actual_counts} != {EXPECTED_COUNTS}")

    resolutions = _read_jsonl(paths["stage3b"] / "candidate_resolution.jsonl")
    status_counts = Counter(str(row.get("status")) for row in resolutions)
    for status, expected in EXPECTED_DISPOSITIONS.items():
        if status_counts[status] != expected:
            mismatches.append(
                f"{status} count: {status_counts[status]} != {expected}"
            )
    report = json.loads(paths["report"].read_text(encoding="utf-8"))
    if int(report.get("formal_measurement_orphan_count", -1)) != 0:
        mismatches.append("formal Measurement orphan count is not zero")
    if int(report.get("multi_reason_review_flag_count", -1)) != 3:
        mismatches.append("multi-reason review flag count is not three")
    if str(report.get("evd_aa96_status")) != "unresolved_for_review":
        mismatches.append("EVD-AA96 evidence-level disposition was not preserved")
    if int(report.get("appearance_quarantine_count", -1)) != 3:
        mismatches.append("three approved appearance repair candidates not quarantined")
    if mismatches:
        raise DeterministicStage3CError("; ".join(mismatches))

    tracked = {
        "stage3a_candidate_sha256": _sha(paths["stage3a"] / "extraction_candidates.jsonl"),
        "stage3a_issue_sha256": _sha(paths["stage3a"] / "extraction_issues.jsonl"),
        "stage3a_evidence_disposition_sha256": _sha(
            paths["stage3a"] / "stage3a_evidence_dispositions.jsonl"
        ),
        "stage3a_coverage_sha256": _sha(paths["stage3a"] / "extraction_coverage.json"),
        "stage3a_report_sha256": _sha(paths["stage3a"] / "stage3a_report.json"),
        "stage3a_checkpoint_sha256": _sha(
            paths["stage3a"] / "stage3a_checkpoint.json"
        ),
        "stage3b_package_sha256": _sha(
            paths["stage3b"] / "resolved_document_package.json"
        ),
        "stage3b_candidate_resolution_sha256": _sha(
            paths["stage3b"] / "candidate_resolution.jsonl"
        ),
        "stage3b_report_artifact_sha256": _sha(
            paths["stage3b"] / "stage3b_report.json"
        ),
    }
    manifest = {
        "version": "stage3c-deterministic-input-snapshot-v1",
        "document_id": DOCUMENT_ID,
        "stage3b_active_revision": "active_artifacts_revision2",
        "approved_bindings": {
            name: actual for name, (actual, _expected) in sha_gates.items()
        },
        "tracked_hashes": tracked,
        "formal_counts": actual_counts,
        "candidate_status_counts": dict(sorted(status_counts.items())),
        "formal_measurement_orphan_count": 0,
        "multi_reason_review_flag_count": 3,
        "appearance_repair_candidate_quarantine_count": 3,
        "evidence_level_unresolved": ["EVD-AA96A1980BA5D60E4148"],
        "schema_version": report.get("schema_version"),
        "field_dictionary_version": report.get("field_dictionary_version"),
        "locator_version": report.get("locator_version"),
    }
    manifest["input_snapshot_sha256"] = hashlib.sha256(
        _canonical_bytes(manifest)
    ).hexdigest()
    return {"package": package, "resolutions": resolutions, "manifest": manifest}


def _derived_dispositions(derived: list[Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for item in derived:
        status = (
            "computed"
            if item.calculation_status == CalculationStatus.COMPUTED
            else "not_computable"
        )
        rows.append(
            {
                "feature_id": item.feature_id,
                "sample_id": item.sample_id,
                "canonical_field_code": item.canonical_field_code,
                "disposition": status,
                "formula_version": item.formula_version,
                "input_fact_ids": list(item.input_fact_ids),
                "input_procedure_step_ids": list(item.input_procedure_step_ids),
                "missing_reason": (
                    item.missing_reason.value if item.missing_reason else None
                ),
                "calculation_warnings": list(item.calculation_warnings),
            }
        )
    return rows


def _derived_trace_audit(
    package: Any, derived: list[Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    samples = {sample.sample_id: sample for sample in package.samples}
    facts = {fact.fact_id: fact for fact in package.formulation_facts}
    steps = {
        step.step_id: step
        for procedure in package.procedures
        for step in procedure.steps
    }
    procedures = {procedure.procedure_id: procedure for procedure in package.procedures}
    ordered_steps = {
        procedure.procedure_id: sorted(procedure.steps, key=lambda step: step.sequence)
        for procedure in package.procedures
    }
    traces: list[dict[str, Any]] = []
    issues: list[str] = []
    computed_ids: list[str] = []
    for feature in derived:
        computed = feature.calculation_status == CalculationStatus.COMPUTED
        if computed:
            computed_ids.append(feature.feature_id)
        if feature.sample_id not in samples:
            issues.append(f"{feature.feature_id}:unknown_sample:{feature.sample_id}")
        input_facts = [
            facts[fact_id]
            for fact_id in feature.input_fact_ids
            if fact_id in facts
        ]
        input_steps = [
            steps[step_id]
            for step_id in feature.input_procedure_step_ids
            if step_id in steps
        ]
        missing_fact_ids = sorted(set(feature.input_fact_ids) - set(facts))
        missing_step_ids = sorted(set(feature.input_procedure_step_ids) - set(steps))
        evidence_ids = sorted(
            {
                evidence_id
                for fact in input_facts
                for evidence_id in fact.evidence_ids
            }
            | {
                evidence_id
                for step in input_steps
                for evidence_id in step.evidence_ids
            }
        )
        procedure_id = input_steps[0].procedure_id if input_steps else None
        procedure = procedures.get(procedure_id or "")
        applicability_basis = None
        applies_to_sample = False
        ordered_step_ids: list[str] = []
        selected_step_ordinal = None
        if procedure is not None:
            ordered_step_ids = [
                step.step_id for step in ordered_steps[procedure.procedure_id]
            ]
            step = input_steps[0]
            if step.applies_to_sample_ids:
                applies_to_sample = feature.sample_id in step.applies_to_sample_ids
                applicability_basis = "explicit_step_applies_to_sample_ids"
            else:
                applies_to_sample = feature.sample_id in procedure.sample_ids
                applicability_basis = "procedure_sample_ids_inheritance"
            if step.step_id in ordered_step_ids:
                selected_step_ordinal = ordered_step_ids.index(step.step_id) + 1
        trace = {
            "feature_id": feature.feature_id,
            "sample_id": feature.sample_id,
            "canonical_field_code": feature.canonical_field_code,
            "calculation_status": feature.calculation_status.value,
            "formula_version": feature.formula_version,
            "input_fact_ids": list(feature.input_fact_ids),
            "input_procedure_step_ids": list(feature.input_procedure_step_ids),
            "input_evidence_ids": evidence_ids,
            "missing_input_fact_ids": missing_fact_ids,
            "missing_input_procedure_step_ids": missing_step_ids,
            "procedure_id": procedure_id,
            "procedure_sample_ids": list(procedure.sample_ids) if procedure else [],
            "ordered_procedure_step_ids": ordered_step_ids,
            "selected_step_ordinal": selected_step_ordinal,
            "sample_applicability_basis": applicability_basis,
            "sample_applicability_valid": applies_to_sample,
            "formula_trace_complete": bool(feature.formula_version)
            and not missing_fact_ids
            and not missing_step_ids,
            "evidence_trace_complete": bool(evidence_ids) if computed else True,
        }
        if computed:
            if not trace["formula_trace_complete"]:
                issues.append(f"{feature.feature_id}:incomplete_formula_trace")
            if not trace["evidence_trace_complete"]:
                issues.append(f"{feature.feature_id}:missing_evidence_trace")
            if feature.canonical_field_code.startswith("derived.process."):
                expected_ordinal = {
                    "derived.process.tr1": 1,
                    "derived.process.tr2": 2,
                    "derived.process.tr3": 3,
                }.get(feature.canonical_field_code)
                if len(input_steps) != 1:
                    issues.append(f"{feature.feature_id}:requires_one_ordered_step")
                if selected_step_ordinal != expected_ordinal:
                    issues.append(
                        f"{feature.feature_id}:step_ordinal:"
                        f"{selected_step_ordinal}!={expected_ordinal}"
                    )
                if not applies_to_sample:
                    issues.append(
                        f"{feature.feature_id}:no_sample_applicability_basis"
                    )
        traces.append(trace)

    duplicate_ids = sorted(
        feature_id
        for feature_id, count in Counter(computed_ids).items()
        if count > 1
    )
    if duplicate_ids:
        issues.append("duplicate_computed_feature_ids:" + ",".join(duplicate_ids))
    audit = {
        "version": "stage3c-derived-trace-audit-v1",
        "document_id": DOCUMENT_ID,
        "valid": not issues,
        "computed_count": len(computed_ids),
        "computed_unique_id_count": len(set(computed_ids)),
        "computed_sample_count": len(
            {
                trace["sample_id"]
                for trace in traces
                if trace["calculation_status"] == "computed"
            }
        ),
        "computed_by_field_code": dict(
            sorted(
                Counter(
                    trace["canonical_field_code"]
                    for trace in traces
                    if trace["calculation_status"] == "computed"
                ).items()
            )
        ),
        "procedure_inheritance_count": sum(
            trace["sample_applicability_basis"]
            == "procedure_sample_ids_inheritance"
            for trace in traces
            if trace["calculation_status"] == "computed"
        ),
        "explicit_step_applicability_count": sum(
            trace["sample_applicability_basis"]
            == "explicit_step_applies_to_sample_ids"
            for trace in traces
            if trace["calculation_status"] == "computed"
        ),
        "formula_trace_complete_count": sum(
            trace["formula_trace_complete"]
            for trace in traces
            if trace["calculation_status"] == "computed"
        ),
        "evidence_trace_complete_count": sum(
            trace["evidence_trace_complete"]
            for trace in traces
            if trace["calculation_status"] == "computed"
        ),
        "issues": issues,
    }
    return traces, audit


def _trace_examples(
    rows: list[dict[str, Any]],
    candidates: dict[str, dict[str, Any]],
    limit: int = 5,
) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    for row in rows[:limit]:
        candidate = candidates.get(str(row.get("candidate_id"))) or {}
        raw = candidate.get("raw_payload") or {}
        examples.append(
            {
                "candidate_id": row.get("candidate_id"),
                "disposition": row.get("disposition"),
                "evidence_ids": list(row.get("evidence_ids") or []),
                "canonical_field_code": raw.get("canonical_property_code"),
                "raw_value": raw.get("raw_value"),
                "raw_unit": raw.get("raw_unit"),
                "local_sample_ref": raw.get("local_sample_ref"),
                "local_test_method_ref": raw.get("local_test_method_ref"),
            }
        )
    return examples


def _scale_readiness(
    *,
    paths: dict[str, Path],
    resolutions: list[dict[str, Any]],
    package: Any,
    normalized_package: Any,
    normalization_records: list[Any],
    derived_rows: list[dict[str, Any]],
    derived_trace_audit: dict[str, Any],
) -> dict[str, Any]:
    stage3a_candidates = _read_jsonl(
        paths["stage3a"] / "extraction_candidates.jsonl"
    )
    candidate_map = {
        str(row.get("candidate_id")): row for row in stage3a_candidates
    }
    by_type_stage3a = Counter(str(row.get("candidate_type")) for row in stage3a_candidates)
    formal_by_type = {
        "sample": len(package.samples),
        "formulation_fact": len(package.formulation_facts),
        "procedure_step": sum(len(p.steps) for p in package.procedures),
        "test_method": len(package.test_methods),
        "measurement": len(package.measurements),
    }
    quarantined_measurements = [
        row
        for row in resolutions
        if row.get("candidate_type") == "measurement"
        and row.get("status") == "quarantined"
    ]
    disposition_counts = Counter(
        str(row.get("disposition")) for row in quarantined_measurements
    )
    recovery_groups = {
        "human_review_recoverable": [
            row
            for row in quarantined_measurements
            if row.get("disposition") == "quarantine_appearance_no_promotion"
        ],
        "new_llm_relation_required": [
            row
            for row in quarantined_measurements
            if row.get("disposition") == "provider_linkage_required"
        ],
        "not_recoverable_under_frozen_dependencies": [
            row
            for row in quarantined_measurements
            if row.get("disposition") == "quarantine_dependency_dropped"
        ],
    }
    measurement_anchor_ids = {
        anchor.evidence_id for anchor in normalized_package.evidence_anchors
    }
    measurement_completeness = {
        "count": len(normalized_package.measurements),
        "sample_complete": sum(bool(row.sample_id) for row in normalized_package.measurements),
        "method_complete": sum(
            bool(row.test_method_id) for row in normalized_package.measurements
        ),
        "evidence_complete": sum(
            bool(row.evidence_ids)
            and all(evidence_id in measurement_anchor_ids for evidence_id in row.evidence_ids)
            for row in normalized_package.measurements
        ),
    }
    norm_counts = Counter(str(row.status) for row in normalization_records)
    derived_counts = Counter(str(row["disposition"]) for row in derived_rows)
    computed_by_field = Counter(
        str(row["canonical_field_code"])
        for row in derived_rows
        if row["disposition"] == "computed"
    )
    not_computable_by_field = Counter(
        str(row["canonical_field_code"])
        for row in derived_rows
        if row["disposition"] == "not_computable"
    )
    not_computable_reasons = Counter(
        warning
        for row in derived_rows
        if row["disposition"] == "not_computable"
        for warning in row["calculation_warnings"]
    )
    promotion = {
        entity_type: {
            "stage3a_candidates": by_type_stage3a[entity_type],
            "stage3b_formal": formal_count,
            "stage3c_normalized": formal_count,
            "promotion_rate_stage3a_to_stage3b": round(
                formal_count / by_type_stage3a[entity_type], 6
            )
            if by_type_stage3a[entity_type]
            else None,
        }
        for entity_type, formal_count in formal_by_type.items()
    }
    return {
        "version": "stage3c-scale-readiness-v1",
        "document_id": DOCUMENT_ID,
        "headline_caveat": (
            "236/279 (84.6%) Measurement candidates are quarantined; the 16 formal "
            "Measurements must not be treated as representative extraction coverage."
        ),
        "funnel": {
            "stage3a_candidates": len(stage3a_candidates),
            "stage3b_formal_entities": sum(formal_by_type.values()),
            "stage3c_normalized_entities": sum(formal_by_type.values()),
            "by_entity_type": promotion,
        },
        "quarantined_measurements": {
            "count": len(quarantined_measurements),
            "of_stage3a_measurement_candidates": by_type_stage3a["measurement"],
            "rate": round(
                len(quarantined_measurements) / by_type_stage3a["measurement"], 6
            ),
            "reason_distribution": dict(sorted(disposition_counts.items())),
            "recovery_classes": {
                name: {
                    "count": len(rows),
                    "examples": _trace_examples(rows, candidate_map),
                }
                for name, rows in recovery_groups.items()
            },
        },
        "formal_measurement_completeness": measurement_completeness,
        "unit_normalization": {
            "successful_identity_or_normalized": norm_counts["identity"]
            + norm_counts["normalized"],
            "identity": norm_counts["identity"],
            "normalized": norm_counts["normalized"],
            "skipped_not_normalizable": norm_counts["not_normalizable"],
            "failed": norm_counts["failed"],
        },
        "derived_features": {
            "status_counts": {
                "computed": derived_counts["computed"],
                "not_computable": derived_counts["not_computable"],
                "unresolved": derived_counts["unresolved"],
                "quarantined": derived_counts["quarantined"],
            },
            "not_computable_reason_distribution": dict(
                sorted(not_computable_reasons.items())
            ),
            "computed_by_field_code": dict(sorted(computed_by_field.items())),
            "not_computable_by_field_code": dict(
                sorted(not_computable_by_field.items())
            ),
            "trace_audit": derived_trace_audit,
            "computed_examples": [
                row for row in derived_rows if row["disposition"] == "computed"
            ][:5],
            "not_computable_examples": [
                row for row in derived_rows if row["disposition"] == "not_computable"
            ][:5],
        },
        "preserved_review_state": {
            "unresolved_candidates": 19,
            "quarantined_candidates": 256,
            "dropped_candidates": 87,
            "multi_reason_review_flags": 3,
            "appearance_repair_candidates_quarantined": 3,
            "evidence_level_unresolved": ["EVD-AA96A1980BA5D60E4148"],
        },
        "scale_recommendation": {
            "suitable_for_unattended_40_document_expansion": False,
            "suitable_for_gated_pilot_expansion": True,
            "conditions": [
                "Resolve or explicitly accept the 31 relation-dependent Measurement cases.",
                "Define a non-numeric appearance/observation contract before "
                "promoting 17 appearance candidates.",
                "Do not revive 188 Measurements whose Sample/TestMethod dependency was dropped.",
                "Monitor Measurement promotion and quarantine rates per document.",
                "Keep provider-free deterministic normalization and trace validation "
                "as release gates.",
            ],
        },
        "checkpoint_binding": {
            "mode": "external_exact_sha_pair_v1",
            "binding_artifact": "scale_readiness_checkpoint_binding.json",
            "checkpoint_contains_scale_readiness_sha256": True,
        },
    }


def _checkpoint_payload(output_dir: Path, input_snapshot_sha256: str) -> dict[str, Any]:
    artifacts = {}
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != "stage3c_checkpoint.json":
            artifacts[path.name] = {
                "sha256": _sha(path),
                "size_bytes": path.stat().st_size,
            }
    fingerprint_payload = {
        "execution_version": EXECUTION_VERSION,
        "input_snapshot_sha256": input_snapshot_sha256,
        "artifacts": artifacts,
    }
    return {
        **fingerprint_payload,
        "fingerprint": hashlib.sha256(
            _canonical_bytes(fingerprint_payload)
        ).hexdigest(),
        "completed": True,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }


def validate_deterministic_stage3c(output_dir: Path) -> dict[str, Any]:
    validation = validate_stage3c_artifact_set(output_dir)
    issues = list(validation.get("issues") or [])
    required_extra = {
        "stage3c_input_snapshot_manifest.json",
        "derived_feature_disposition.jsonl",
        "derived_feature_trace.jsonl",
        "derived_feature_trace_audit.json",
        "scale_readiness_report.json",
        "scale_readiness_checkpoint_binding.json",
        "stage3c_active_manifest.json",
        "stage3c_checkpoint.json",
    }
    issues.extend(
        f"missing deterministic artifact: {name}"
        for name in sorted(required_extra)
        if not (output_dir / name).is_file()
    )
    if not issues:
        report = json.loads((output_dir / "stage3c_report.json").read_text())
        usage = json.loads((output_dir / "usage_report.json").read_text())
        checkpoint = json.loads((output_dir / "stage3c_checkpoint.json").read_text())
        package = document_package_from_canonical_payload(
            json.loads((output_dir / "normalized_document_package.json").read_text())
        )
        if report.get("status") != "normalized":
            issues.append("Stage 3C report status is not normalized")
        for field in ("provider_calls", "real_provider_calls", "mock_calls", "fallback_calls"):
            if int(usage.get(field, -1)) != 0:
                issues.append(f"{field} must be zero")
        if _count_package(package) != EXPECTED_COUNTS:
            issues.append("normalized formal counts changed")
        if not checkpoint.get("completed"):
            issues.append("checkpoint is not completed")
        for name, meta in (checkpoint.get("artifacts") or {}).items():
            path = output_dir / name
            if not path.is_file() or _sha(path) != meta.get("sha256"):
                issues.append(f"checkpoint artifact hash mismatch: {name}")
        scale = json.loads((output_dir / "scale_readiness_report.json").read_text())
        trace_audit = json.loads(
            (output_dir / "derived_feature_trace_audit.json").read_text()
        )
        binding = json.loads(
            (output_dir / "scale_readiness_checkpoint_binding.json").read_text()
        )
        if int(scale["quarantined_measurements"]["count"]) != 236:
            issues.append("scale report quarantined Measurement count mismatch")
        if not trace_audit.get("valid"):
            issues.append("computed DerivedFeature trace audit is invalid")
        if int(trace_audit.get("computed_count", -1)) != 111:
            issues.append("computed DerivedFeature count is not 111")
        if int(trace_audit.get("computed_unique_id_count", -1)) != 111:
            issues.append("computed DerivedFeature IDs are not unique")
        if int(trace_audit.get("computed_sample_count", -1)) != 37:
            issues.append("computed DerivedFeatures do not cover exactly 37 samples")
        if int(trace_audit.get("formula_trace_complete_count", -1)) != 111:
            issues.append("computed DerivedFeature formula trace is incomplete")
        if int(trace_audit.get("evidence_trace_complete_count", -1)) != 111:
            issues.append("computed DerivedFeature evidence trace is incomplete")
        if binding.get("stage3c_checkpoint_sha256") != _sha(
            output_dir / "stage3c_checkpoint.json"
        ):
            issues.append("scale-readiness binding checkpoint SHA mismatch")
        if binding.get("scale_readiness_report_sha256") != _sha(
            output_dir / "scale_readiness_report.json"
        ):
            issues.append("scale-readiness binding report SHA mismatch")
        checkpoint_scale = (checkpoint.get("artifacts") or {}).get(
            "scale_readiness_report.json", {}
        )
        if checkpoint_scale.get("sha256") != binding.get(
            "scale_readiness_report_sha256"
        ):
            issues.append("checkpoint does not bind scale-readiness report SHA")
        if scale["preserved_review_state"]["evidence_level_unresolved"] != [
            "EVD-AA96A1980BA5D60E4148"
        ]:
            issues.append("evidence-level unresolved state was not preserved")
    return {
        "valid": not issues,
        "status": "valid" if not issues else "corrupt",
        "issues": issues,
    }


def run(*, resume: bool = True) -> dict[str, Any]:
    project_root = _project_root()
    paths = _paths(project_root)
    frozen = _freeze_inputs(paths)
    output_dir = paths["output"]
    checkpoint_path = output_dir / "stage3c_checkpoint.json"

    if output_dir.exists() and any(output_dir.iterdir()):
        validation = validate_deterministic_stage3c(output_dir)
        checkpoint = (
            json.loads(checkpoint_path.read_text(encoding="utf-8"))
            if checkpoint_path.is_file()
            else {}
        )
        if (
            resume
            and validation["valid"]
            and checkpoint.get("input_snapshot_sha256")
            == frozen["manifest"]["input_snapshot_sha256"]
        ):
            return {
                "status": "valid",
                "resumed": True,
                "provider_calls": 0,
                "output_dir": str(output_dir),
                "checkpoint_sha256": _sha(checkpoint_path),
                "artifact_hashes": checkpoint["artifacts"],
                "validation": validation,
            }
        raise DeterministicStage3CError(
            "write-once Stage 3C revision already exists but is not a matching valid resume"
        )

    output_dir.mkdir(parents=True, exist_ok=False)
    package = frozen["package"]
    resolutions = frozen["resolutions"]
    measurements, uncertainty_audits = audit_and_dedupe_measurements(
        document_id=DOCUMENT_ID,
        measurements=list(package.measurements),
    )
    uncertainty_summary = audit_summary(uncertainty_audits)

    proposals = [
        UnitBasisProposal(
            entity_id=fact.fact_id,
            entity_type="formulation_fact",
            target_unit=fact.raw_unit,
            target_basis=fact.value_basis,
            convertible=True,
            reason="deterministic identity normalization; value basis frozen",
            evidence_ids=list(fact.evidence_ids),
        )
        for fact in package.formulation_facts
    ]
    normalized_facts, fact_records = _apply_unit_normalization(
        document_id=DOCUMENT_ID,
        facts=list(package.formulation_facts),
        proposals=proposals,
    )
    normalized_measurements, measurement_records = _normalize_measurements(
        document_id=DOCUMENT_ID,
        measurements=measurements,
    )
    normalization_records = [*fact_records, *measurement_records]

    source_raw = {
        fact.fact_id: (fact.raw_value, fact.raw_unit, fact.value_basis)
        for fact in package.formulation_facts
    }
    for fact in normalized_facts:
        if (fact.raw_value, fact.raw_unit, fact.value_basis) != source_raw[fact.fact_id]:
            raise DeterministicStage3CError(
                f"source raw/value-basis mutation: {fact.fact_id}"
            )
    for source, normalized in zip(measurements, normalized_measurements, strict=True):
        if (source.raw_value, source.raw_unit) != (
            normalized.raw_value,
            normalized.raw_unit,
        ):
            raise DeterministicStage3CError(
                f"measurement raw value mutation: {source.measurement_id}"
            )

    procedure_steps = [
        step for procedure in package.procedures for step in procedure.steps
    ]
    procedure_sample_ids_by_id = {
        procedure.procedure_id: set(procedure.sample_ids)
        for procedure in package.procedures
    }
    derived = compute_all_derived_features(
        document_id=DOCUMENT_ID,
        samples=list(package.samples),
        facts=normalized_facts,
        steps=procedure_steps,
        unresolved_procedure_candidate_ids=set(),
        procedure_sample_ids_by_id=procedure_sample_ids_by_id,
    )
    derived_rows = _derived_dispositions(derived)
    derived_traces, derived_trace_audit = _derived_trace_audit(package, derived)
    if not derived_trace_audit["valid"]:
        raise DeterministicStage3CError(
            "computed DerivedFeature trace gate failed: "
            + "; ".join(derived_trace_audit["issues"])
        )
    normalized_package = package.model_copy(
        deep=True,
        update={
            "formulation_facts": normalized_facts,
            "measurements": normalized_measurements,
            "derived_features": derived,
        },
    )

    settings = Settings()
    stage3b_report = json.loads(
        (paths["stage3b"] / "stage3b_report.json").read_text(encoding="utf-8")
    )
    metadata = Stage3CArtifactMetadata(
        document_id=DOCUMENT_ID,
        source_hash=str(stage3b_report["source_hash"]),
        stage3b_artifact_version=str(stage3b_report["artifact_version"]),
        prompt_versions=STAGE3C_PROMPT_VERSIONS,
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.LOCAL_DETERMINISTIC,
        patent_inheritance_status=str(stage3b_report["patent_inheritance_status"]),
    )
    usage = Stage3CUsageReport(**metadata.model_dump())
    computed = sum(row["disposition"] == "computed" for row in derived_rows)
    not_computable = sum(
        row["disposition"] == "not_computable" for row in derived_rows
    )
    report = Stage3CReport(
        **metadata.model_dump(),
        status="normalized",
        measurement_count_before_dedupe=len(package.measurements),
        measurement_count_after_dedupe=len(normalized_measurements),
        plus_minus_pairs_merged=int(uncertainty_summary["pairs_merged"]),
        slash_dispositions={},
        normalization_counts={
            "records": len(normalization_records),
            "identity": sum(row.status == "identity" for row in normalization_records),
            "normalized": sum(
                row.status == "normalized" for row in normalization_records
            ),
            "not_normalizable": sum(
                row.status == "not_normalizable" for row in normalization_records
            ),
            "failed": sum(row.status == "failed" for row in normalization_records),
        },
        derived_feature_counts={
            "total": len(derived_rows),
            "computed": computed,
            "not_computable": not_computable,
            "unresolved": 0,
            "quarantined": 0,
        },
        not_computable_counts=dict(
            sorted(
                Counter(
                    warning
                    for row in derived_rows
                    if row["disposition"] == "not_computable"
                    for warning in row["calculation_warnings"]
                ).items()
            )
        ),
        formal_counts={
            **EXPECTED_COUNTS,
            "derived_features": len(derived_rows),
        },
        journal_relation_path_validated=True,
        warnings=[
            "236/279 Measurement candidates remain quarantined upstream.",
            "Three appearance repair candidates remain quarantined.",
            "EVD-AA96 remains evidence-level unresolved_for_review.",
        ],
        errors=[],
    )

    scale = _scale_readiness(
        paths=paths,
        resolutions=resolutions,
        package=package,
        normalized_package=normalized_package,
        normalization_records=normalization_records,
        derived_rows=derived_rows,
        derived_trace_audit=derived_trace_audit,
    )
    input_manifest = frozen["manifest"]
    _atomic_json(output_dir / "stage3c_input_snapshot_manifest.json", input_manifest)
    _atomic_jsonl(
        output_dir / "measurement_uncertainty_audit.jsonl", uncertainty_audits
    )
    _atomic_jsonl(output_dir / "slash_expression_disposition.jsonl", [])
    _atomic_jsonl(output_dir / "normalization_records.jsonl", normalization_records)
    _atomic_jsonl(output_dir / "derived_features.jsonl", derived)
    _atomic_jsonl(output_dir / "derived_feature_disposition.jsonl", derived_rows)
    _atomic_jsonl(output_dir / "derived_feature_trace.jsonl", derived_traces)
    _atomic_json(
        output_dir / "derived_feature_trace_audit.json", derived_trace_audit
    )
    _atomic_jsonl(output_dir / "normalization_issues.jsonl", [])
    _atomic_json(
        output_dir / "normalized_document_package.json",
        canonical_document_package_payload(normalized_package),
    )
    _atomic_json(output_dir / "usage_report.json", usage.model_dump(mode="json"))
    _atomic_json(output_dir / "stage3c_report.json", report.model_dump(mode="json"))
    _atomic_json(output_dir / "scale_readiness_report.json", scale)

    active_manifest = {
        "version": "stage3c-active-revision-manifest-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "revision": REVISION_NAME,
        "dependency_status": "bound_to_stage3b_active_artifacts_revision2",
        "input_snapshot_sha256": input_manifest["input_snapshot_sha256"],
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "inactive_predecessors": [
            "07_stage3c/documents/real/THS-EF260825E03E (legacy root)",
            "all prior Stage3C revisions",
        ],
    }
    _atomic_json(output_dir / "stage3c_active_manifest.json", active_manifest)
    checkpoint = _checkpoint_payload(
        output_dir, input_manifest["input_snapshot_sha256"]
    )
    _atomic_json(checkpoint_path, checkpoint)
    scale_binding = {
        "version": "scale-readiness-checkpoint-binding-v1",
        "document_id": DOCUMENT_ID,
        "stage3c_revision": REVISION_NAME,
        "stage3c_checkpoint_sha256": _sha(checkpoint_path),
        "scale_readiness_report_sha256": _sha(
            output_dir / "scale_readiness_report.json"
        ),
        "checkpoint_scale_readiness_report_sha256": checkpoint["artifacts"][
            "scale_readiness_report.json"
        ]["sha256"],
        "provider_calls": 0,
    }
    _atomic_json(
        output_dir / "scale_readiness_checkpoint_binding.json", scale_binding
    )
    validation = validate_deterministic_stage3c(output_dir)
    if not validation["valid"]:
        raise DeterministicStage3CError(
            "deterministic Stage 3C validation failed: "
            + "; ".join(validation["issues"])
        )

    pointer = {
        "version": "stage3c-active-revision-pointer-v1",
        "document_id": DOCUMENT_ID,
        "status": "active",
        "relative_path": f"revisions/{REVISION_NAME}",
        "checkpoint_sha256": _sha(checkpoint_path),
        "stage3c_report_sha256": _sha(output_dir / "stage3c_report.json"),
        "scale_readiness_report_sha256": _sha(
            output_dir / "scale_readiness_report.json"
        ),
        "scale_readiness_checkpoint_binding_sha256": _sha(
            output_dir / "scale_readiness_checkpoint_binding.json"
        ),
        "input_snapshot_sha256": input_manifest["input_snapshot_sha256"],
        "legacy_root_status": "inactive_stale",
    }
    pointer_path = paths["stage3c_root"] / "stage3c_active_revision.json"
    if pointer_path.exists():
        existing = json.loads(pointer_path.read_text(encoding="utf-8"))
        if existing != pointer:
            raise DeterministicStage3CError(
                "write-once Stage 3C active pointer already differs"
            )
    else:
        _atomic_json(pointer_path, pointer)
    return {
        "status": "valid",
        "resumed": False,
        "provider_calls": 0,
        "output_dir": str(output_dir),
        "checkpoint_sha256": _sha(checkpoint_path),
        "stage3c_report_sha256": _sha(output_dir / "stage3c_report.json"),
        "input_snapshot_sha256": input_manifest["input_snapshot_sha256"],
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
        raise DeterministicStage3CError(
            f"this approved executor is bound only to {DOCUMENT_ID}"
        )
    result = run(resume=args.resume)
    if args.json_output:
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
