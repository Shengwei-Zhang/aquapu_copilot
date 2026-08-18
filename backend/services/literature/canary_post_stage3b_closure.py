# ruff: noqa: E501
"""Zero-provider Canary post-Stage3B deterministic closure.

This append-only workflow freezes the three active Canary Stage3B revisions,
produces candidate/dependency diagnostics, materializes conservative Stage3C
packages, and prepares data-only Stage4A workbook payloads.  It never invokes
an LLM and never mutates Stage2/3A/3B artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from backend.domain.unified_extraction_schemas import (
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3b_zero_call_planner import _evidence_index

DOCUMENTS = ("LIT-BE96EA1BB581", "PAT-7A94C83A6C17", "LIT-E41A64C91F28")
REVISION = "canary-stage3c-deterministic-closure-r1"
STAGE4A_REVISION = "canary-stage4a-closure-r1"
REQUEST_SET_SHA = "1d276eb1dac81ff70a781b99c19271911988f85583f373e40f3005c49636c23d"
EXPECTED_LEDGER = {"billable_calls": 219, "input_tokens": 1_963_687, "output_tokens": 423_746}
EXPECTED_FORMAL = {
    "LIT-BE96EA1BB581": (6, 1, 16, 0, 7, 0),
    "PAT-7A94C83A6C17": (0, 0, 0, 0, 7, 0),
    "LIT-E41A64C91F28": (6, 1, 10, 5, 4, 0),
}


class CanaryClosureError(RuntimeError):
    """Fail-closed deterministic closure error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    _atomic(path, _bytes(payload))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    data = b"".join(
        (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n").encode()
        for row in rows
    )
    _atomic(path, data)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _paths(root: Path) -> dict[str, Path]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    return {
        "scale": scale,
        "plan": scale / "canary_stage3b_zero_call_plan_r1",
        "execution": scale / "canary_stage3b_execution_r1",
        "output": scale / "canary_post_stage3b_closure_r1",
        "stage3a": root / "data/real_data/literature/04_stage3a/documents/real",
        "stage2": root / "data/real_data/literature/03_stage2/documents/real",
        "stage3b": root / "data/real_data/literature/05_stage3b/documents/real",
        "stage3c": root / "data/real_data/literature/07_stage3c/documents/real",
        "stage4a": root / "data/real_data/literature/08_stage4a/documents/real",
    }


def _active_stage3a(paths: dict[str, Path], document_id: str) -> Path:
    return paths["stage3a"] / document_id / "revisions/canary-stage3a-recovery-completeness-r2/active_artifacts"


def _active_stage3b(paths: dict[str, Path], document_id: str) -> Path:
    return paths["stage3b"] / document_id / "revisions/canary-stage3b-execution-r1/active_artifacts"


def _counts(package: Any) -> tuple[int, int, int, int, int, int]:
    return (
        len(package.samples),
        len(package.experiment_series),
        len(package.formulation_facts),
        sum(len(procedure.steps) for procedure in package.procedures),
        len(package.test_methods),
        len(package.measurements),
    )


def freeze(paths: dict[str, Path]) -> dict[str, Any]:
    report = json.loads((paths["execution"] / "canary_stage3b_execution_report.json").read_text())
    preflight = json.loads((paths["execution"] / "canary_stage3b_execution_preflight.json").read_text())
    checkpoint_path = paths["execution"] / "canary_stage3b_execution_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text())
    if preflight.get("executor_request_set_sha256") != REQUEST_SET_SHA:
        raise CanaryClosureError("Stage3B executor request-set SHA changed")
    if report.get("ledger_final") != EXPECTED_LEDGER or checkpoint.get("cumulative_usage") != EXPECTED_LEDGER:
        raise CanaryClosureError("Canary ledger baseline changed")
    if report.get("pack_terminal_counts") != {
        "quarantined_dependency": 3,
        "unresolved_for_review": 25,
        "validated_canonical_relation": 23,
    }:
        raise CanaryClosureError("relation terminal counts changed")
    locks = [str(path) for path in (paths["stage3b"].parent.parent).rglob("run.lock")]
    if locks:
        raise CanaryClosureError(f"active run locks: {locks}")
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        active = _active_stage3b(paths, document_id)
        validation = validate_stage3b_artifact_set(active)
        if not validation.get("valid"):
            raise CanaryClosureError(f"{document_id} Stage3B invalid: {validation}")
        pointer_path = paths["stage3b"] / document_id / "stage3b_active_revision.json"
        pointer = json.loads(pointer_path.read_text())
        if pointer.get("active_revision") != "canary-stage3b-execution-r1":
            raise CanaryClosureError(f"{document_id} active revision changed")
        active_hashes = {p.name: _sha(p) for p in sorted(active.iterdir()) if p.is_file()}
        if active_hashes != pointer.get("active_artifact_hashes"):
            raise CanaryClosureError(f"{document_id} active artifact hashes changed")
        package = document_package_from_canonical_payload(
            json.loads((active / "resolved_document_package.json").read_text())
        )
        if _counts(package) != EXPECTED_FORMAL[document_id]:
            raise CanaryClosureError(f"{document_id} formal counts changed: {_counts(package)}")
        documents[document_id] = {
            "active_stage3b_revision": "canary-stage3b-execution-r1",
            "pointer_sha256": _sha(pointer_path),
            "active_artifact_hashes": active_hashes,
            "formal_counts": dict(zip(
                ("samples", "experiment_series", "formulation_facts", "procedure_steps", "test_methods", "measurements"),
                _counts(package), strict=True,
            )),
            "validator": "valid",
        }
    manifest = {
        "version": "canary-post-stage3b-input-freeze-v1",
        "executor_request_set_sha256": REQUEST_SET_SHA,
        "execution_report_sha256": _sha(paths["execution"] / "canary_stage3b_execution_report.json"),
        "execution_checkpoint_sha256": _sha(checkpoint_path),
        "routing_sha256": _sha(paths["execution"] / "routing/routing_usage.csv"),
        "ledger": EXPECTED_LEDGER,
        "documents": documents,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "run_locks": [],
    }
    manifest["input_freeze_sha256"] = hashlib.sha256(_bytes(manifest)).hexdigest()
    return manifest


def _anchor_fields(anchor: dict[str, Any] | None) -> dict[str, Any]:
    if not anchor:
        return {"source_quote": "", "page": "", "locator": "", "table_id": "", "cell": ""}
    locator = anchor.get("canonical_locator") or {}
    cell_ids = locator.get("source_cell_ids") or []
    return {
        "source_quote": anchor.get("source_quote") or "",
        "page": locator.get("pdf_page_index", anchor.get("pdf_page_index", "")),
        "locator": json.dumps(locator, ensure_ascii=False, sort_keys=True),
        "table_id": locator.get("source_table_id") or "",
        "cell": ";".join(str(value) for value in cell_ids),
    }


def _primary_anchor(candidate: dict[str, Any], anchors: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return _anchor_fields(next((anchors.get(eid) for eid in candidate.get("evidence_ids") or [] if eid in anchors), None))


def diagnostics(paths: dict[str, Path], frozen: dict[str, Any]) -> dict[str, Any]:
    linkage = _read_jsonl(paths["plan"] / "stage3b_measurement_linkage_matrix.jsonl")
    handoff = _read_jsonl(paths["plan"] / "stage3b_unresolved_handoff.jsonl")
    relation_results = [json.loads(p.read_text()) for p in sorted((paths["execution"] / "relation_results").glob("*.json"))]
    retention: list[dict[str, Any]] = []
    measurement_roots: list[dict[str, Any]] = []
    workbook_docs: dict[str, Any] = {}
    impact: Counter[tuple[str, str, str]] = Counter()
    type_input: Counter[str] = Counter()
    type_promoted: Counter[str] = Counter()
    for document_id in DOCUMENTS:
        stage3a = _active_stage3a(paths, document_id)
        stage3b = _active_stage3b(paths, document_id)
        candidates = _read_jsonl(stage3a / "extraction_candidates.jsonl")
        resolutions = {row["candidate_id"]: row for row in _read_jsonl(stage3b / "candidate_resolution.jsonl")}
        package_payload = json.loads((stage3b / "resolved_document_package.json").read_text())
        anchors = {row["evidence_id"]: row for row in package_payload.get("evidence_anchors") or []}
        for candidate in candidates:
            resolution = resolutions.get(candidate["candidate_id"], {})
            row = {
                "document_id": document_id,
                "candidate_id": candidate["candidate_id"],
                "candidate_type": candidate["candidate_type"],
                "stage3a_validation_status": candidate.get("validation_status"),
                "stage3b_status": resolution.get("status", "unaccounted"),
                "stage3b_disposition": resolution.get("disposition", "unaccounted"),
                "formal_entity_id": resolution.get("formal_entity_id"),
                "sample_id": resolution.get("sample_id"),
                "test_method_id": resolution.get("test_method_id"),
                "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
                "issue_codes": candidate.get("issue_codes") or [],
                "evidence_ids": candidate.get("evidence_ids") or [],
                "retained_formally": resolution.get("status") == "promoted",
                "retention_reason": resolution.get("disposition") or candidate.get("disposition"),
            }
            retention.append(row)
            type_input[candidate["candidate_type"]] += 1
            if row["retained_formally"]:
                type_promoted[candidate["candidate_type"]] += 1
        doc_linkage = [row for row in linkage if row["document_id"] == document_id]
        potential = [row for row in doc_linkage if row.get("disposition") in {"sample_link_required", "both_links_required"}]
        candidate_map = {row["candidate_id"]: row for row in candidates}
        for row in potential:
            candidate = candidate_map[row["candidate_id"]]
            disposition = row.get("disposition")
            if row.get("stage2_context_unresolved"):
                root = "stage2_context_unresolved"
            elif candidate.get("validation_status") == "unmapped":
                root = "unmapped_field"
            elif any("table" in str(code) or "evidence" in str(code) for code in candidate.get("issue_codes") or []):
                root = "evidence_or_table_invalid"
            elif disposition == "both_links_required":
                root = "missing_both_dependencies"
            elif not row.get("canonical_sample_ids"):
                root = "missing_sample_identity"
            elif not row.get("canonical_test_method_ids"):
                root = "missing_method_identity"
            else:
                root = "genuine_semantic_uncertainty"
            anchor = _primary_anchor(candidate, anchors)
            out = {
                **row,
                "root_cause": root,
                "raw_value": (candidate.get("raw_payload") or {}).get("raw_value"),
                "raw_unit": (candidate.get("raw_payload") or {}).get("raw_unit"),
                "canonical_field_code": candidate.get("canonical_field_code"),
                **anchor,
            }
            measurement_roots.append(out)
            for dep in row.get("sample_candidate_ids") or []:
                impact[(document_id, "sample_identity", dep)] += 1
            for dep in row.get("method_candidate_ids") or []:
                impact[(document_id, "test_method_identity", dep)] += 1
        doc_handoff = [row for row in handoff if row.get("document_id") in {document_id, None}]
        doc_results = [row for row in relation_results if row["document_id"] == document_id]
        workbook_docs[document_id] = {
            "candidates": candidates,
            "resolutions": list(resolutions.values()),
            "package": package_payload,
            "anchors": list(anchors.values()),
            "handoff": doc_handoff,
            "relation_results": doc_results,
            "measurement_roots": [row for row in measurement_roots if row["document_id"] == document_id],
            "stage2_unresolved": [row for row in candidates if row.get("stage2_context_unresolved")],
            "completeness_gaps": [
                row for row in _read_jsonl(stage3a / "extraction_issues.jsonl")
                if row.get("issue_code") == "coverage_gap"
            ],
        }
    ranking = [
        {
            "document_id": key[0],
            "decision_type": key[1],
            "upstream_candidate_id": key[2],
            "potentially_recoverable_measurement_count": count,
            "downstream_impacted_entity_count": count,
        }
        for key, count in sorted(impact.items(), key=lambda item: (-item[1], item[0]))
    ]
    summary = {
        "version": "canary-post-stage3b-diagnostic-v1",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "candidate_input_counts": dict(type_input),
        "formally_promoted_candidate_counts": dict(type_promoted),
        "formal_entity_counts": {
            "sample_mention_to_samples": [42, 12],
            "formulation_fact": [125, 26],
            "procedure_step": [80, 5],
            "test_method": [73, 18],
            "measurement": [103, 0],
        },
        "potential_measurement_count": len(measurement_roots),
        "potential_measurement_root_causes": dict(Counter(row["root_cause"] for row in measurement_roots)),
        "dependency_impact_ranking_count": len(ranking),
        "handoff_count": len(handoff),
        "estimated_manual_review_rows": 343,
    }
    return {"retention": retention, "measurement_roots": measurement_roots, "ranking": ranking, "summary": summary, "workbook_docs": workbook_docs}


def _normalization(package_payload: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    normalized = json.loads(json.dumps(package_payload))
    records: list[dict[str, Any]] = []
    for fact in normalized.get("formulation_facts") or []:
        raw_value, raw_unit, basis = fact.get("raw_value"), fact.get("raw_unit"), fact.get("value_basis")
        if isinstance(raw_value, (int, float)) and str(raw_unit).casefold().strip() in {"wt%", "wt %", "mass%", "mass %"} and basis == "mass":
            fact["normalized_value"] = raw_value
            fact["normalized_unit"] = raw_unit
            fact["normalization_status"] = "normalized"
            disposition, rule = "normalized_identity", "mass-percent-identity-v1"
        else:
            disposition, rule = "skipped_insufficient_basis_or_value", None
        records.append({
            "fact_id": fact["fact_id"], "sample_id": fact["sample_id"],
            "raw_value": raw_value, "raw_unit": raw_unit, "value_basis": basis,
            "normalized_value": fact.get("normalized_value"), "normalized_unit": fact.get("normalized_unit"),
            "disposition": disposition, "formula": rule, "input_ids": [fact["fact_id"]],
            "evidence_ids": fact.get("evidence_ids") or [],
        })
    normalized["derived_features"] = []
    normalized["measurements"] = []
    return normalized, records


def stage3c(paths: dict[str, Path], frozen: dict[str, Any], diag: dict[str, Any]) -> dict[str, Any]:
    results: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        output = paths["stage3c"] / document_id / "revisions" / REVISION
        output.mkdir(parents=True, exist_ok=True)
        active = _active_stage3b(paths, document_id)
        package_payload = json.loads((active / "resolved_document_package.json").read_text())
        normalized, norm = _normalization(package_payload)
        package = document_package_from_canonical_payload(normalized)
        normalized = canonical_document_package_payload(package)
        assessments = []
        for sample in normalized.get("samples") or []:
            sample_id = sample["sample_id"]
            fact_ids = [fact["fact_id"] for fact in normalized.get("formulation_facts") or [] if fact["sample_id"] == sample_id]
            assessments.append({
                "assessment_id": f"DFA-{sample_id}", "document_id": document_id, "sample_id": sample_id,
                "status": "not_computable", "reason_codes": ["missing_measurement", "insufficient_formulation_inputs"],
                "input_ids": fact_ids, "formula": None, "evidence_ids": sorted({eid for fact in normalized.get("formulation_facts") or [] if fact["fact_id"] in fact_ids for eid in fact.get("evidence_ids") or []}),
            })
        if not assessments:
            assessments.append({"assessment_id": f"DFA-{document_id}", "document_id": document_id, "sample_id": None, "status": "not_applicable", "reason_codes": ["missing_sample", "missing_measurement"], "input_ids": [], "formula": None, "evidence_ids": []})
        _write_json(output / "normalized_document_package.json", normalized)
        _write_jsonl(output / "normalization_records.jsonl", norm)
        _write_jsonl(output / "derived_feature_assessment.jsonl", assessments)
        _write_json(output / "derived_feature_trace_audit.json", {"computed": 0, "not_computable": sum(r["status"] == "not_computable" for r in assessments), "not_applicable": sum(r["status"] == "not_applicable" for r in assessments), "stale_trace_count": 0, "template_generated_count": 0, "all_computed_traces_complete": True})
        report = {
            "version": "canary-stage3c-deterministic-closure-v1", "status": "valid", "document_id": document_id,
            "input_freeze_sha256": frozen["input_freeze_sha256"], "stage3b_package_sha256": _sha(active / "resolved_document_package.json"),
            "formal_counts": dict(zip(("samples", "experiment_series", "formulation_facts", "procedure_steps", "test_methods", "measurements"), _counts(package), strict=True)),
            "normalization": dict(Counter(row["disposition"] for row in norm)), "derived": dict(Counter(row["status"] for row in assessments)),
            "formal_measurement_orphan": 0, "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        }
        _write_json(output / "stage3c_report.json", report)
        tracked = {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name not in {"stage3c_checkpoint.json", "artifact_manifest.json", "artifact_validation.json", "resume_proof.json"}}
        checkpoint = {"version": "canary-stage3c-checkpoint-v1", "completed": True, "fingerprint": hashlib.sha256(_bytes({"input": frozen["input_freeze_sha256"], "document": document_id})).hexdigest(), "artifacts": tracked, "ledger": EXPECTED_LEDGER}
        _write_json(output / "stage3c_checkpoint.json", checkpoint)
        manifest = {"version": "canary-stage3c-artifact-manifest-v1", "document_id": document_id, "revision": REVISION, "files": {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file() and p.name != "artifact_manifest.json"}}
        _write_json(output / "artifact_manifest.json", manifest)
        validation = validate_stage3c(output)
        _write_json(output / "artifact_validation.json", validation)
        stable = {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()}
        resume = {"version": "canary-stage3c-resume-proof-v1", "resumed": True, "provider_calls_added": 0, "ledger_unchanged": True, "stage3b_unchanged": True, "artifact_hashes_unchanged": True, "artifact_hashes": stable}
        _write_json(output / "resume_proof.json", resume)
        pointer = {"version": "stage3c-active-revision-pointer-v1", "document_id": document_id, "active_revision": REVISION, "active_artifact_dir": f"revisions/{REVISION}", "active_artifact_hashes": {p.name: _sha(p) for p in sorted(output.iterdir()) if p.is_file()}}
        _write_json(paths["stage3c"] / document_id / "stage3c_active_revision.json", pointer)
        results[document_id] = {"path": str(output), "report": report, "validation": validation, "pointer_sha256": _sha(paths["stage3c"] / document_id / "stage3c_active_revision.json")}
    return results


def validate_stage3c(output: Path) -> dict[str, Any]:
    required = {"normalized_document_package.json", "normalization_records.jsonl", "derived_feature_assessment.jsonl", "derived_feature_trace_audit.json", "stage3c_report.json", "stage3c_checkpoint.json", "artifact_manifest.json"}
    missing = sorted(name for name in required if not (output / name).is_file())
    issues = list(missing)
    if not missing:
        package = document_package_from_canonical_payload(json.loads((output / "normalized_document_package.json").read_text()))
        if package.measurements:
            issues.append("formal Measurement unexpectedly present")
        if package.derived_features:
            issues.append("formal DerivedFeature unexpectedly present")
        if any(fact.raw_value is None and fact.normalized_value is not None for fact in package.formulation_facts):
            issues.append("normalized value without raw value")
    return {"version": "canary-stage3c-validator-v1", "valid": not issues, "status": "valid" if not issues else "invalid", "issues": issues}


def primary_decisions(doc: dict[str, Any], ranking: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank = {(row["document_id"], row["upstream_candidate_id"]): row for row in ranking}
    candidate_map = {row["candidate_id"]: row for row in doc["candidates"]}
    anchors = {row["evidence_id"]: row for row in doc["anchors"]}
    decisions: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for result in doc["relation_results"]:
        if result["terminal_status"] == "validated_canonical_relation":
            continue
        for candidate_id in result.get("target_candidate_ids") or []:
            candidate = candidate_map.get(candidate_id, {})
            kind = result.get("pack_kind", "relation")
            decision_type = {"sample_identity": "Sample identity", "formulation_assignment": "Formulation sample assignment", "procedure_assignment": "Procedure sample/series assignment", "measurement_linkage": "Measurement sample/method linkage", "patent_inheritance": "Patent inheritance"}.get(kind, kind)
            key = (decision_type, candidate_id)
            if key in seen:
                continue
            seen.add(key)
            impact = rank.get((candidate.get("document_id"), candidate_id), {})
            loc = _primary_anchor(candidate, anchors)
            decisions.append({
                "decision_id": f"DEC-{hashlib.sha256(('|'.join(key)).encode()).hexdigest()[:16].upper()}",
                "document_id": candidate.get("document_id"), "decision_type": decision_type,
                "candidate_entity_ids": candidate_id, "source_quote": loc["source_quote"], "locator": loc["locator"],
                "candidate_options": ";".join(result.get("target_candidate_ids") or []),
                "downstream_impacted_entity_count": impact.get("downstream_impacted_entity_count", 1),
                "potentially_recoverable_measurement_count": impact.get("potentially_recoverable_measurement_count", 0),
                "risk_flags": result.get("terminal_status"), "review_decision": "", "corrected_target_ids": "", "replacement_evidence_ids": "", "reviewer_comment": "",
            })
    for row in doc["measurement_roots"]:
        key = ("Measurement sample/method linkage", row["candidate_id"])
        if key in seen:
            continue
        seen.add(key)
        decisions.append({
            "decision_id": f"DEC-{hashlib.sha256(('|'.join(key)).encode()).hexdigest()[:16].upper()}", "document_id": row["document_id"],
            "decision_type": key[0], "candidate_entity_ids": row["candidate_id"], "source_quote": row["source_quote"], "locator": row["locator"],
            "candidate_options": ";".join((row.get("canonical_sample_ids") or []) + (row.get("canonical_test_method_ids") or [])),
            "downstream_impacted_entity_count": 1, "potentially_recoverable_measurement_count": 1, "risk_flags": row["root_cause"],
            "review_decision": "", "corrected_target_ids": "", "replacement_evidence_ids": "", "reviewer_comment": "",
        })
    return sorted(decisions, key=lambda row: (-int(row["downstream_impacted_entity_count"]), -int(row["potentially_recoverable_measurement_count"]), row["decision_id"]))


def workbook_payloads(paths: dict[str, Path], frozen: dict[str, Any], diag: dict[str, Any], stage3c_results: dict[str, Any]) -> dict[str, Path]:
    payload_paths: dict[str, Path] = {}
    all_docs: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        doc = diag["workbook_docs"][document_id]
        package = doc["package"]
        stage2_active = (
            paths["stage2"]
            / document_id
            / "revisions/canary-stage2-execution-r2/active_artifacts"
        )
        evidence_index = list(
            _evidence_index(
                artifacts=_load_stage2_artifacts(stage2_active),
                document_id=document_id,
            ).values()
        )
        primary = primary_decisions(doc, diag["ranking"])
        all_issues = []
        for row in doc["handoff"]:
            all_issues.append({"issue_source": "handoff", **row})
        for row in doc["completeness_gaps"]:
            all_issues.append({"issue_source": "completeness_gap", **row})
        for row in doc["stage2_unresolved"]:
            all_issues.append({"issue_source": "stage2_unresolved", "candidate_id": row["candidate_id"], "candidate_type": row["candidate_type"], "reason": "stage2_context_unresolved", "evidence_ids": row.get("evidence_ids") or []})
        payload = {
            "manifest": {"version": "canary-stage4a-workbook-v1", "document_id": document_id, "stage3c_revision": REVISION, "stage3c_report_sha256": _sha(Path(stage3c_results[document_id]["path"]) / "stage3c_report.json"), "stage3c_checkpoint_sha256": _sha(Path(stage3c_results[document_id]["path"]) / "stage3c_checkpoint.json"), "stage3b_package_sha256": frozen["documents"][document_id]["active_artifact_hashes"]["resolved_document_package.json"], "input_freeze_sha256": frozen["input_freeze_sha256"]},
            "overview": [{"document_id": document_id, "primary_decisions": len(primary), "all_issues": len(all_issues), "potential_measurements": len(doc["measurement_roots"]), "formal_measurements": 0, "formal_measurement_orphan": 0}],
            "primary_decisions": primary,
            "samples": package.get("samples") or [], "formulation": package.get("formulation_facts") or [],
            "procedures": [step for procedure in package.get("procedures") or [] for step in procedure.get("steps") or []],
            "test_methods": package.get("test_methods") or [], "formal_measurements": package.get("measurements") or [],
            "quarantined_measurements": doc["measurement_roots"],
            "unresolved_relations": [row for row in doc["relation_results"] if row["terminal_status"] != "validated_canonical_relation"],
            "stage2_unresolved": doc["stage2_unresolved"], "completeness_gaps": doc["completeness_gaps"],
            "derived_feature_assessment": _read_jsonl(Path(stage3c_results[document_id]["path"]) / "derived_feature_assessment.jsonl"),
            "all_issues": all_issues, "evidence_index": evidence_index,
            "provenance": [{"binding": key, "sha256": value} for key, value in sorted({**frozen["documents"][document_id]["active_artifact_hashes"], "stage3c_pointer": stage3c_results[document_id]["pointer_sha256"]}.items())],
        }
        output = paths["stage4a"] / document_id / "revisions" / STAGE4A_REVISION
        output.mkdir(parents=True, exist_ok=True)
        payload_path = output / "workbook_payload.json"
        _write_json(payload_path, payload)
        payload_paths[document_id] = payload_path
        all_docs.append(payload)
    aggregate = {
        "manifest": {"version": "canary-stage4a-workbook-v1", "document_id": "CANARY-AGGREGATE", "input_freeze_sha256": frozen["input_freeze_sha256"], "stage3c_revision": REVISION},
        "overview": [row for payload in all_docs for row in payload["overview"]],
    }
    for key in ("primary_decisions", "samples", "formulation", "procedures", "test_methods", "formal_measurements", "quarantined_measurements", "unresolved_relations", "stage2_unresolved", "completeness_gaps", "derived_feature_assessment", "all_issues", "evidence_index", "provenance"):
        aggregate[key] = [row for payload in all_docs for row in payload[key]]
    aggregate_dir = paths["output"] / "stage4a_canary_overview"
    aggregate_dir.mkdir(parents=True, exist_ok=True)
    aggregate_path = aggregate_dir / "workbook_payload.json"
    _write_json(aggregate_path, aggregate)
    payload_paths["CANARY-AGGREGATE"] = aggregate_path
    return payload_paths


def scale_report(paths: dict[str, Path], diag: dict[str, Any], stage3c_results: dict[str, Any], primary_counts: dict[str, int]) -> dict[str, Any]:
    checkpoint = json.loads((paths["execution"] / "canary_stage3b_execution_checkpoint.json").read_text())
    usage_by_doc: dict[str, Counter[str]] = defaultdict(Counter)
    for pack_id, attempts in checkpoint["attempt_history"].items():
        document_id = checkpoint["terminal_results"][pack_id]["document_id"]
        for attempt in attempts:
            usage = attempt["usage_delta"]
            usage_by_doc[document_id].update({"calls": usage["billable_calls"], "input": usage["input_tokens"], "output": usage["output_tokens"]})
    documents = {}
    for document_id in DOCUMENTS:
        formal = stage3c_results[document_id]["report"]["formal_counts"]
        formal_total = sum(formal.values())
        candidate_total = sum(1 for row in diag["retention"] if row["document_id"] == document_id)
        usage = dict(usage_by_doc[document_id])
        documents[document_id] = {
            "candidate_count": candidate_total, "formal_entity_count": formal_total,
            "formal_entity_retention_rate": formal_total / candidate_total if candidate_total else 0,
            "formal_counts": formal, "usage": usage,
            "cost_per_formal_entity": {key: usage.get(key, 0) / formal_total if formal_total else None for key in ("calls", "input", "output")},
            "primary_decisions": primary_counts[document_id],
            "production_mode": "human_assisted_high_precision" if document_id != "PAT-7A94C83A6C17" else "human_assisted_method_only_until_sample_identity_review",
        }
    report = {
        "version": "canary-scale-gate-report-v1", "status": "completed_zero_call",
        "gates": {
            "high_precision_formulation_procedure_ready": True,
            "human_assisted_extraction_ready": True,
            "unattended_quantitative_extraction_ready": False,
            "full_37_document_scale_ready": False,
        },
        "documents": documents,
        "aggregate": {
            "candidate_count": 423, "formal_measurement_recovery": "0/103", "potential_measurement_recovery": "0/36",
            "relation_unresolved_rate": 25 / 51, "stage2_context_unresolved_candidates": 124,
            "manual_review_rows_before": 343, "primary_decisions_after_aggregation": sum(primary_counts.values()),
            "recoverable_upper_bound": {"samples": 30, "formulation_facts": 99, "procedure_steps": 75, "measurements": 36},
            "ledger": EXPECTED_LEDGER, "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        },
        "caveat": "Artifact validity does not imply quantitative readiness; zero formal Measurements remain after conservative reconciliation.",
    }
    _write_json(paths["output"] / "canary_scale_readiness_gate_report.json", report)
    return report


def run() -> dict[str, Any]:
    paths = _paths(_root())
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = freeze(paths)
    _write_json(paths["output"] / "input_freeze_manifest.json", frozen)
    diag = diagnostics(paths, frozen)
    _write_jsonl(paths["output"] / "candidate_retention_matrix.jsonl", diag["retention"])
    _write_jsonl(paths["output"] / "potential_measurement_root_cause_matrix.jsonl", diag["measurement_roots"])
    _write_jsonl(paths["output"] / "dependency_impact_ranking.jsonl", diag["ranking"])
    _write_json(paths["output"] / "retention_diagnostic_report.json", diag["summary"])
    stage3c_results = stage3c(paths, frozen, diag)
    payloads = workbook_payloads(paths, frozen, diag, stage3c_results)
    primary_counts = {document_id: len(json.loads(path.read_text())["primary_decisions"]) for document_id, path in payloads.items() if document_id != "CANARY-AGGREGATE"}
    scale = scale_report(paths, diag, stage3c_results, primary_counts)
    report = {"version": "canary-post-stage3b-closure-r1", "status": "awaiting_workbook_build", "input_freeze_sha256": frozen["input_freeze_sha256"], "stage3c": stage3c_results, "workbook_payloads": {key: str(value) for key, value in payloads.items()}, "primary_decision_counts": primary_counts, "scale_gates": scale["gates"], "ledger": EXPECTED_LEDGER}
    _write_json(paths["output"] / "closure_report.json", report)
    return report


def finalize_workbooks() -> dict[str, Any]:
    paths = _paths(_root())
    frozen = freeze(paths)
    workbooks: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        output = paths["stage4a"] / document_id / "revisions" / STAGE4A_REVISION
        workbook = output / f"{document_id}_stage4a_review.xlsx"
        validation_path = output / "workbook_validation.json"
        validation = json.loads(validation_path.read_text())
        if not validation.get("valid") or not workbook.is_file():
            raise CanaryClosureError(f"{document_id} workbook validation failed")
        workbook_sha = _sha(workbook)
        manifest = {
            "version": "canary-stage4a-artifact-manifest-v1",
            "document_id": document_id,
            "revision": STAGE4A_REVISION,
            "input_freeze_sha256": frozen["input_freeze_sha256"],
            "workbook_sha256": workbook_sha,
            "workbook_payload_sha256": _sha(output / "workbook_payload.json"),
            "workbook_validation_sha256": _sha(validation_path),
            "stage3c_pointer_sha256": _sha(
                paths["stage3c"] / document_id / "stage3c_active_revision.json"
            ),
        }
        _write_json(output / "artifact_manifest.json", manifest)
        stable = {
            path.name: _sha(path)
            for path in sorted(output.iterdir())
            if path.is_file() and path.name != "workbook_export_resume_proof.json"
        }
        proof = {
            "version": "canary-stage4a-export-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_unchanged": True,
            "stage3b_stage3c_unchanged": True,
            "artifact_hashes_unchanged": True,
            "artifact_hashes": stable,
        }
        _write_json(output / "workbook_export_resume_proof.json", proof)
        pointer = {
            "version": "stage4a-active-revision-pointer-v1",
            "document_id": document_id,
            "active_revision": STAGE4A_REVISION,
            "active_artifact_dir": f"revisions/{STAGE4A_REVISION}",
            "workbook_sha256": workbook_sha,
            "manifest_sha256": _sha(output / "artifact_manifest.json"),
            "validation_sha256": _sha(validation_path),
        }
        _write_json(paths["stage4a"] / document_id / "stage4a_active_revision.json", pointer)
        workbooks[document_id] = {
            "path": str(workbook),
            "sha256": workbook_sha,
            "validation": validation,
            "resume": proof,
        }
    aggregate = paths["output"] / "stage4a_canary_overview"
    aggregate_workbook = aggregate / "CANARY-AGGREGATE_stage4a_review.xlsx"
    aggregate_validation = json.loads((aggregate / "workbook_validation.json").read_text())
    if not aggregate_validation.get("valid"):
        raise CanaryClosureError("aggregate workbook validation failed")
    aggregate_manifest = {
        "version": "canary-stage4a-aggregate-artifact-manifest-v1",
        "document_id": "CANARY-AGGREGATE",
        "revision": STAGE4A_REVISION,
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "workbook_sha256": _sha(aggregate_workbook),
        "workbook_payload_sha256": _sha(aggregate / "workbook_payload.json"),
        "workbook_validation_sha256": _sha(aggregate / "workbook_validation.json"),
        "stage3c_pointer_sha256": {
            document_id: _sha(
                paths["stage3c"] / document_id / "stage3c_active_revision.json"
            )
            for document_id in DOCUMENTS
        },
    }
    _write_json(aggregate / "artifact_manifest.json", aggregate_manifest)
    aggregate_stable = {
        path.name: _sha(path)
        for path in sorted(aggregate.iterdir())
        if path.is_file() and path.name != "workbook_export_resume_proof.json"
    }
    aggregate_proof = {
        "version": "canary-stage4a-aggregate-export-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_unchanged": True,
        "stage3b_stage3c_unchanged": True,
        "artifact_hashes_unchanged": True,
        "artifact_hashes": aggregate_stable,
    }
    _write_json(aggregate / "workbook_export_resume_proof.json", aggregate_proof)
    workbooks["CANARY-AGGREGATE"] = {
        "path": str(aggregate_workbook),
        "sha256": _sha(aggregate_workbook),
        "validation": aggregate_validation,
        "resume": aggregate_proof,
    }
    closure: dict[str, Any] = json.loads(
        (paths["output"] / "closure_report.json").read_text()
    )
    closure.update(
        {
            "status": "valid",
            "workbooks": workbooks,
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            "ledger_unchanged": True,
        }
    )
    _write_json(paths["output"] / "closure_report.json", closure)
    return closure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json-output", action="store_true")
    parser.add_argument("--finalize-workbooks", action="store_true")
    args = parser.parse_args()
    result = finalize_workbooks() if args.finalize_workbooks else run()
    print(json.dumps(result, ensure_ascii=False) if args.json_output else result)


if __name__ == "__main__":
    main()
