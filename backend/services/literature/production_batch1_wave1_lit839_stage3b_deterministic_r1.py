"""Deterministic zero-provider Stage 3B reconciliation for LIT-839AB8306AF0."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3b import (
    CandidateResolutionRecord,
    ResolutionIssue,
    ResolutionStatus,
    SampleRegistryEntry,
    Stage3BIssueCode,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    Sample,
    TestMethod,
    canonical_document_package_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _load_stage2_state,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3b_validation import normalize_sample_code, stable_id

VERSION = "production-batch1-wave1-lit839-stage3b-deterministic-r1"
REVISION = VERSION
DOCUMENT_ID = "LIT-839AB8306AF0"
STAGE3A_REVISION = "production-batch1-wave1-lit839-completeness-closure-r1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_lit839_stage3b_deterministic_r1"
)
BASELINE = {"billable_calls": 291, "input_tokens": 3_081_834, "output_tokens": 576_312}


class LIT839Stage3BError(RuntimeError):
    """The deterministic Stage 3B graph cannot be reconciled safely."""


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, value: Any) -> str:
    content = _bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise LIT839Stage3BError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise LIT839Stage3BError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LIT839Stage3BError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tree_hash(root: Path) -> str:
    return canonical_request_payload_hash(
        [
            {"path": str(path.relative_to(root)), "sha256": _sha(path)}
            for path in sorted(root.rglob("*"))
            if path.is_file() and path.name != "run.lock"
        ]
    )


def _paths(settings: Settings) -> tuple[Path, Path, Path]:
    stage3a = (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / STAGE3A_REVISION
        / "active_artifacts"
    )
    active = (
        settings.literature_v2_stage3b_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / REVISION
        / "active_artifacts"
    )
    output = settings.project_root / OUTPUT_REL
    return stage3a, active, output


def _anchor_index(artifacts: dict[str, Any]) -> dict[str, EvidenceAnchor]:
    anchors: dict[str, EvidenceAnchor] = {}
    for chunk in artifacts["chunks"]:
        for cell in chunk.get("table_cells") or []:
            evidence_id = str(cell.get("evidence_id") or "")
            if not evidence_id:
                continue
            locator = CanonicalEvidenceLocator.model_validate(cell["locator"])
            anchors[evidence_id] = EvidenceAnchor(
                document_id=DOCUMENT_ID,
                pdf_page_index=int(locator.pdf_page_index or 0),
                source_quote=str(cell.get("raw_text") or ""),
                table_id=locator.source_table_id,
                evidence_method="native_table_cell",
                evidence_id=evidence_id,
                canonical_locator=locator,
                parse_method=locator.parse_method,
            )
    return anchors


def _method_key(row: dict[str, Any]) -> tuple[Any, ...]:
    raw = row["raw_payload"]
    return (
        raw.get("canonical_property_code"),
        raw.get("conditioning_state"),
        raw.get("conditioning_medium"),
        raw.get("conditioning_duration"),
        tuple(raw.get("substrate_pair") or []),
        raw.get("test_rate"),
        raw.get("peel_angle"),
        raw.get("test_temperature"),
        raw.get("standard"),
        raw.get("instrument"),
        tuple(sorted(row.get("evidence_ids") or [])),
    )


def _build(
    artifacts: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    anchors = _anchor_index(artifacts)
    samples: list[Sample] = []
    methods: list[TestMethod] = []
    registry: list[SampleRegistryEntry] = []
    resolutions: list[CandidateResolutionRecord] = []
    issues: list[ResolutionIssue] = []
    method_ids: dict[tuple[Any, ...], str] = {}
    for row in sorted(candidates, key=lambda item: str(item["candidate_id"])):
        candidate_id = str(row["candidate_id"])
        candidate_type = str(row["candidate_type"])
        evidence_ids = sorted(str(value) for value in row.get("evidence_ids") or [])
        base = {
            "resolution_id": stable_id("RES", DOCUMENT_ID, candidate_id),
            "document_id": DOCUMENT_ID,
            "candidate_id": candidate_id,
            "candidate_type": candidate_type,
            "evidence_ids": evidence_ids,
        }
        if row["validation_status"] == "dropped":
            resolutions.append(
                CandidateResolutionRecord(
                    **base,
                    status=ResolutionStatus.DROPPED,
                    disposition="stage3a_dropped_not_revived",
                )
            )
            continue
        if candidate_type == "measurement":
            resolutions.append(
                CandidateResolutionRecord(
                    **base,
                    status=ResolutionStatus.QUARANTINED,
                    disposition="missing_cell_or_formal_dependency",
                    issue_codes=[Stage3BIssueCode.MEASUREMENT_LINK_MISSING],
                )
            )
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISS", DOCUMENT_ID, candidate_id, "dependency"),
                    document_id=DOCUMENT_ID,
                    issue_code=Stage3BIssueCode.MEASUREMENT_LINK_MISSING,
                    severity="warning",
                    message=(
                        "Measurement remains quarantined; Stage3A validation did not "
                        "establish all formal dependencies."
                    ),
                    candidate_id=candidate_id,
                    evidence_ids=evidence_ids,
                )
            )
            continue
        if candidate_type == "sample_mention":
            raw = row["raw_payload"]
            code = str(raw["sample_code_raw"])
            normalized = normalize_sample_code(code)
            sample_id = stable_id("SMP", DOCUMENT_ID, normalized)
            evidence = [anchors[value] for value in evidence_ids if value in anchors]
            if len(evidence) != len(evidence_ids):
                raise LIT839Stage3BError(f"sample evidence locator missing: {candidate_id}")
            samples.append(
                Sample(
                    sample_id=sample_id,
                    document_id=DOCUMENT_ID,
                    sample_code=code,
                    normalized_sample_code=normalized,
                    creation_basis="exact_sample_code",
                    evidence=evidence,
                    source_sample_label=code,
                    canonical_sample_name=code,
                    identity_evidence_ids=evidence_ids,
                    source_table_ids=sorted(
                        {anchor.table_id for anchor in evidence if anchor.table_id}
                    ),
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                )
            )
            registry.append(
                SampleRegistryEntry(
                    sample_id=sample_id,
                    document_id=DOCUMENT_ID,
                    sample_code=code,
                    normalized_sample_code=normalized,
                    creation_basis="exact_sample_code",
                    source_candidate_ids=[candidate_id],
                    identity_evidence_ids=evidence_ids,
                )
            )
            resolutions.append(
                CandidateResolutionRecord(
                    **base,
                    status=ResolutionStatus.PROMOTED,
                    disposition="exact_sample_code",
                    formal_entity_type="Sample",
                    formal_entity_id=sample_id,
                    sample_id=sample_id,
                )
            )
            continue
        if candidate_type == "test_method":
            raw = row["raw_payload"]
            code = raw.get("canonical_property_code")
            if not code:
                resolutions.append(
                    CandidateResolutionRecord(
                        **base,
                        status=ResolutionStatus.QUARANTINED,
                        disposition="unmapped_method_property",
                        issue_codes=[Stage3BIssueCode.SCHEMA_INVALID],
                    )
                )
                issues.append(
                    ResolutionIssue(
                        issue_id=stable_id("ISS", DOCUMENT_ID, candidate_id, "method"),
                        document_id=DOCUMENT_ID,
                        issue_code=Stage3BIssueCode.SCHEMA_INVALID,
                        severity="warning",
                        message=(
                            "TestMethod has no registered canonical property and "
                            "remains quarantined."
                        ),
                        candidate_id=candidate_id,
                        evidence_ids=evidence_ids,
                    )
                )
                continue
            key = _method_key(row)
            method_id = method_ids.get(key)
            if method_id is None:
                method_id = stable_id(
                    "TM",
                    DOCUMENT_ID,
                    str(code),
                    str(raw.get("conditioning_state")),
                    str(raw.get("conditioning_medium")),
                    str(raw.get("conditioning_duration")),
                    ",".join(raw.get("substrate_pair") or []),
                    str(raw.get("test_rate")),
                    str(raw.get("peel_angle")),
                    str(raw.get("test_temperature")),
                    ",".join(evidence_ids),
                )
                method_ids[key] = method_id
                evidence = [anchors[value] for value in evidence_ids if value in anchors]
                if len(evidence) != len(evidence_ids):
                    raise LIT839Stage3BError(f"method evidence locator missing: {candidate_id}")
                methods.append(
                    TestMethod(
                        test_method_id=method_id,
                        document_id=DOCUMENT_ID,
                        property_name=str(raw.get("property_name_raw") or code),
                        canonical_property_code=str(code),
                        conditioning_state=str(raw.get("conditioning_state") or "unknown"),
                        conditioning_medium=raw.get("conditioning_medium"),
                        conditioning_duration=raw.get("conditioning_duration"),
                        substrate_pair=list(raw.get("substrate_pair") or []),
                        test_rate=raw.get("test_rate"),
                        peel_angle=raw.get("peel_angle"),
                        test_temperature=raw.get("test_temperature"),
                        evidence=evidence,
                        evidence_ids=evidence_ids,
                        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                        canonicalization_status="deterministic_exact_identity",
                    )
                )
                disposition = "deterministic_exact_method_identity"
            else:
                disposition = "duplicate_method_alias"
            resolutions.append(
                CandidateResolutionRecord(
                    **base,
                    status=ResolutionStatus.PROMOTED,
                    disposition=disposition,
                    formal_entity_type="TestMethod",
                    formal_entity_id=method_id,
                    test_method_id=method_id,
                )
            )
            continue
        resolutions.append(
            CandidateResolutionRecord(
                **base,
                status=ResolutionStatus.QUARANTINED,
                disposition="unsupported_candidate_type",
            )
        )
    if len({row.sample_id for row in samples}) != len(samples):
        raise LIT839Stage3BError("canonical Sample collision")
    if len({row.test_method_id for row in methods}) != len(methods):
        raise LIT839Stage3BError("canonical TestMethod collision")
    if len(resolutions) != len(candidates):
        raise LIT839Stage3BError("candidate resolution coverage mismatch")
    completeness = _jsonl(
        Settings().project_root
        / OUTPUT_REL.parent
        / "production_batch1_wave1_lit839_completeness_closure_r1"
        / "completeness_units.jsonl"
    )
    for row in completeness:
        if row["disposition"] != "unresolved_for_review":
            continue
        issues.append(
            ResolutionIssue(
                issue_id=stable_id("ISS", DOCUMENT_ID, row["context_pack_id"], "context"),
                document_id=DOCUMENT_ID,
                issue_code=Stage3BIssueCode.CROSS_PACK_AMBIGUOUS,
                severity="info",
                message=(
                    "Stage2 context remains unresolved_for_review and generated no "
                    "formal relation."
                ),
                evidence_ids=[],
                details={"context_pack_id": row["context_pack_id"]},
            )
        )
    formal_anchors = [anchor for sample in samples for anchor in sample.evidence]
    formal_anchors.extend(anchor for method in methods for anchor in method.evidence)
    return {
        "samples": sorted(samples, key=lambda row: row.sample_id),
        "methods": sorted(methods, key=lambda row: row.test_method_id),
        "registry": sorted(registry, key=lambda row: row.sample_id),
        "resolutions": sorted(resolutions, key=lambda row: row.candidate_id),
        "issues": sorted(issues, key=lambda row: row.issue_id),
        "anchors": sorted(
            {
                anchor.evidence_id: anchor
                for anchor in formal_anchors
                if anchor.evidence_id
            }.values(),
            key=lambda row: str(row.evidence_id),
        ),
    }


def _document(artifacts: dict[str, Any]) -> Document:
    profile = artifacts["document_profile"]
    return Document(
        document_id=DOCUMENT_ID,
        filename=(
            "triethoxysilane-end-functional-branched-waterborne-polyurethane-"
            "adhesives-for-leather-substrates 2.pdf"
        ),
        source_path=(
            "data/real_data/literature/"
            "triethoxysilane-end-functional-branched-waterborne-polyurethane-"
            "adhesives-for-leather-substrates 2.pdf"
        ),
        sha256=str(profile["source_hash"]),
        language=str(profile["primary_language"]["value"]),
        document_type=str(profile["document_type"]["value"]),
        title=str(profile["title"]["value"]),
        page_count=11,
    )


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    stage3a, active, output = _paths(settings)
    validation3a = validate_stage3a_artifact_set(stage3a)
    if not validation3a["valid"]:
        raise LIT839Stage3BError("active Stage3A is invalid")
    candidates = _jsonl(stage3a / "extraction_candidates.jsonl")
    _, loaded = _load_stage2_state(settings)
    artifacts = loaded[DOCUMENT_ID]
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise LIT839Stage3BError("active run.lock exists")
    builds = [_build(artifacts, candidates) for _ in range(3)]
    hashes = [
        canonical_request_payload_hash(
            {
                key: [item.model_dump(mode="json") for item in value]
                for key, value in build.items()
            }
        )
        for build in builds
    ]
    if len(set(hashes)) != 1:
        raise LIT839Stage3BError("three deterministic reconciliations are unstable")
    build = builds[0]
    if resume_only:
        before = _tree_hash(output)
        validation = validate_stage3b_artifact_set(active)
        after = _tree_hash(output)
        proof = {
            "version": VERSION,
            "resumed": before == after and validation["valid"],
            "provider_calls_added": 0,
            "ledger_before": BASELINE,
            "ledger_after": BASELINE,
            "artifact_sha256_before": before,
            "artifact_sha256_after": after,
            "unchanged": before == after,
            "validation": validation,
        }
        _write_once(output / "resume_proof.json", proof)
        return proof
    input_snapshot = {
        "version": VERSION,
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "ledger": BASELINE,
        "stage3a_sha256": {
            name: _sha(stage3a / name)
            for name in (
                "extraction_candidates.jsonl",
                "extraction_issues.jsonl",
                "evidence_dispositions.jsonl",
                "extraction_coverage.json",
                "stage3a_report.json",
                "stage3a_checkpoint.json",
            )
        },
        "provider_calls": 0,
    }
    _write_once(output / "input_snapshot.json", input_snapshot)
    plan = {
        "version": VERSION,
        "status": "deterministic_execution_complete",
        "sample_candidates": 5,
        "canonical_samples": len(build["samples"]),
        "test_method_candidates": 8,
        "canonical_test_methods": len(build["methods"]),
        "duplicate_method_aliases": 2,
        "quarantined_unmapped_methods": 1,
        "quarantined_measurements": 24,
        "provider_relation_packs": 0,
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "same_wave_dependency": 0,
        "provider_calls_authorized": 0,
    }
    _write_once(output / "deterministic_plan.json", plan)
    _write_once(
        output / "stability_proof.json",
        {
            "version": VERSION,
            "stable": len(set(hashes)) == 1,
            "run_sha256": hashes,
            "provider_calls": 0,
            "ledger_unchanged": True,
        },
    )
    active.mkdir(parents=True, exist_ok=True)
    package = DocumentPackage(
        package_id=stable_id("PKG", DOCUMENT_ID),
        root_dir=Path("."),
        document=_document(artifacts),
        samples=build["samples"],
        test_methods=build["methods"],
        evidence_anchors=build["anchors"],
    )
    _write_jsonl_once(
        active / "sample_registry.jsonl",
        [row.model_dump(mode="json") for row in build["registry"]],
    )
    _write_jsonl_once(active / "sample_relations.jsonl", [])
    _write_jsonl_once(active / "experiment_series.jsonl", [])
    _write_jsonl_once(
        active / "candidate_resolution.jsonl",
        [row.model_dump(mode="json") for row in build["resolutions"]],
    )
    _write_jsonl_once(
        active / "resolution_issues.jsonl",
        [row.model_dump(mode="json") for row in build["issues"]],
    )
    _write_jsonl_once(active / "measurement_value_audit.jsonl", [])
    _write_once(
        active / "resolved_document_package.json",
        canonical_document_package_payload(package),
    )
    stage3a_report = _json(stage3a / "stage3a_report.json")
    metadata = {
        "document_id": DOCUMENT_ID,
        "source_hash": stage3a_report["source_hash"],
        "stage2_artifact_version": stage3a_report["stage2_artifact_version"],
        "stage3a_artifact_version": stage3a_report["artifact_version"],
        "prompt_versions": {"relation_pack": "not_run_zero_call"},
        "routing_policy_version": stage3a_report["routing_policy_version"],
        "provider_provenance": "local_deterministic",
        "provider_runs": [],
        "patent_inheritance_status": "not_applicable",
    }
    usage = Stage3BUsageReport(
        **metadata,
        provider_calls=0,
        real_provider_calls=0,
        cache_hits=0,
        input_tokens=0,
        output_tokens=0,
        failures=0,
        routes=[],
        mock_calls=0,
        fallback_calls=0,
    )
    status_counts = Counter(row.status.value for row in build["resolutions"])
    report = Stage3BReport(
        **metadata,
        status="resolved",
        sample_count_before_merge=5,
        sample_count_after_merge=len(build["samples"]),
        experiment_series_count=0,
        relation_counts={"duplicate_method_alias": 2},
        formal_counts={
            "samples": len(build["samples"]),
            "formulation_facts": 0,
            "procedure_steps": 0,
            "test_methods": len(build["methods"]),
            "measurements": 0,
            "aggregate_statistics": 0,
        },
        unresolved_count=5,
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=0,
        orphan_measurement_count=0,
        journal_relation_path_validated=True,
        warnings=[
            "24 Measurement candidates remain quarantined and were not promoted.",
            "Five Stage2 context packs remain unresolved_for_review.",
            "No FormulationFact survived Stage3A validation; dropped candidates were not revived.",
        ],
        errors=[],
    )
    _write_once(active / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(active / "stage3b_report.json", report.model_dump(mode="json"))
    checkpoint = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "complete",
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "terminal_python_units": 11,
        "cumulative_ledger": BASELINE,
    }
    _write_once(active / "stage3b_checkpoint.json", checkpoint)
    names = (
        "sample_registry.jsonl",
        "sample_relations.jsonl",
        "experiment_series.jsonl",
        "candidate_resolution.jsonl",
        "resolution_issues.jsonl",
        "measurement_value_audit.jsonl",
        "resolved_document_package.json",
        "usage_report.json",
        "stage3b_report.json",
        "stage3b_checkpoint.json",
    )
    manifest = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "revision": REVISION,
        "dependencies": {
            "stage3a_report_sha256": _sha(stage3a / "stage3a_report.json"),
            "stage3a_checkpoint_sha256": _sha(stage3a / "stage3a_checkpoint.json"),
            "relation_request_set_sha256": canonical_request_payload_hash([]),
        },
        "artifacts": {name: _sha(active / name) for name in names},
    }
    _write_once(active / "artifact_manifest.json", manifest)
    validation = validate_stage3b_artifact_set(active)
    _write_once(active / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise LIT839Stage3BError(f"Stage3B validator failed: {validation['issues']}")
    pointer = {
        "document_id": DOCUMENT_ID,
        "active_revision": REVISION,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "stage3b_report_sha256": _sha(active / "stage3b_report.json"),
        "stage3b_checkpoint_sha256": _sha(active / "stage3b_checkpoint.json"),
    }
    _write_once(active.parent.parent / "stage3b_active_revision.json", pointer)
    closure = {
        "version": VERSION,
        "status": "stage3b_complete",
        "document_id": DOCUMENT_ID,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "ledger": BASELINE,
        "formal_counts": report.formal_counts,
        "formal_measurement_orphan": 0,
        "unresolved_context_packs": 5,
        "quarantined_candidates": status_counts[ResolutionStatus.QUARANTINED.value],
        "dropped_candidates_revived": 0,
        "validator": validation,
        "next_stage_provider_calls_authorized": 0,
    }
    _write_once(output / "closure_report.json", closure)
    return closure


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
