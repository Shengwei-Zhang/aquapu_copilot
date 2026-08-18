"""Conservative zero-provider Stage 3B closure for Production Batch 1 Wave 2."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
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
    PU_SEMANTIC_SCHEMA_VERSION,
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FormulationFact,
    Measurement,
    MissingReason,
    NormalizationStatus,
    Sample,
    TestMethod,
    ValueBasis,
    canonical_document_package_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.production_batch1_wave1_lit839_stage3b_deterministic_r1 import (
    _atomic,
    _bytes,
    _tree_hash,
    _write_jsonl_once,
    _write_once,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.stage3a_pipeline import (
    _build_validation_context,
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    _test_method_identity_key,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3b_validation import normalize_sample_code, stable_id

VERSION = "production-batch1-wave2-stage3b-deterministic-r2"
STAGE3A_REVISION = "production-batch1-wave2-stage3a-deterministic-completeness-r2"
LEDGER = {"billable_calls": 371, "input_tokens": 3_574_075, "output_tokens": 730_205}
SOURCE_INFO = {
    "LIT-9F629C04BE48": {
        "path": (
            "data/real_data/literature/highly-stable-tough-adhesive-anticorrosive-"
            "and-antifouling-waterborne-polyurethane-from-synergistic-"
            "perfluoroalcohol.pdf"
        ),
        "pages": 12,
    },
    "LIT-C4E98A769737": {
        "path": (
            "data/real_data/literature/11Macromolecular Rapid Communications - "
            "2021 - Li - Waterborne Polyurethane Enhanced  Adhesive  and Ionic "
            "Conductive Hydrogel 2.pdf"
        ),
        "pages": 18,
    },
    "PAT-EC67F2823834": {
        "path": "data/real_data/patents/CN202511234245_FullTextImage.pdf",
        "pages": 11,
    },
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Wave2Stage2Error(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _paths(settings: Settings, document_id: str) -> tuple[Path, Path, Path]:
    stage3a = (
        settings.literature_v2_stage3a_root
        / "real"
        / document_id
        / "revisions"
        / STAGE3A_REVISION
        / "active_artifacts"
    )
    active = (
        settings.literature_v2_stage3b_root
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
    return stage3a, active, audit


def _document(document_id: str, artifacts: dict[str, Any]) -> Document:
    profile = artifacts["document_profile"]
    info = SOURCE_INFO[document_id]
    source_path = str(info["path"])
    return Document(
        document_id=document_id,
        filename=Path(source_path).name,
        source_path=source_path,
        sha256=str(profile["source_hash"]),
        language=str(profile["primary_language"]["value"]),
        document_type=str(profile["document_type"]["value"]),
        title=str(profile["title"]["value"]),
        page_count=int(str(info["pages"])),
    )


def _build(
    document_id: str, artifacts: dict[str, Any], rows: list[dict[str, Any]]
) -> dict[str, Any]:
    ctx = _build_validation_context(document_id, artifacts)
    anchors: dict[str, EvidenceAnchor] = {}

    def anchor(evidence_id: str) -> EvidenceAnchor:
        if evidence_id in anchors:
            return anchors[evidence_id]
        record = ctx.evidence.get(evidence_id)
        if record is None:
            raise Wave2Stage2Error(f"unknown evidence {document_id}/{evidence_id}")
        locator = CanonicalEvidenceLocator(
            locator_type=(
                EvidenceLocatorType.TABLE_CELL
                if record.is_table_cell and record.table_id
                else EvidenceLocatorType.LOGICAL_LINE
            ),
            source_table_id=record.table_id,
            source_cell_ids=[evidence_id] if record.is_table_cell else [],
            table_row_index=record.row_index,
            table_column_index=record.column_index,
            line_start=None if record.is_table_cell else 1,
            line_end=None if record.is_table_cell else 1,
            source_checksum=hashlib.sha256(record.text.encode()).hexdigest(),
            parse_method="stage2",
        )
        result = EvidenceAnchor(
            evidence_id=evidence_id,
            document_id=document_id,
            pdf_page_index=0,
            source_quote=record.text[:500] or None,
            table_id=record.table_id,
            evidence_method="stage3b_deterministic_resolution",
            canonical_locator=locator,
        )
        anchors[evidence_id] = result
        return result

    by_id = {str(row["candidate_id"]): row for row in rows}
    resolutions: dict[str, CandidateResolutionRecord] = {}
    issues: list[ResolutionIssue] = []
    sample_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sample_labels: dict[str, str] = {}
    for row in rows:
        if row["candidate_type"] != "sample_mention":
            continue
        if row["validation_status"] != "validated":
            continue
        payload = row.get("raw_payload") or {}
        code = str(payload.get("sample_code_raw") or "").strip()
        if not code:
            source_quote = str(payload.get("source_quote") or "").strip()
            match = re.match(
                r"^(实施例\s*\d+|对比例\s*\d+|Example\s+\d+|Comparative\s+Example\s+\d+)",
                source_quote,
                flags=re.IGNORECASE,
            )
            code = match.group(1) if match else ""
        if code:
            normalized = normalize_sample_code(code)
            sample_groups[normalized].append(row)
            sample_labels.setdefault(normalized, code)

    samples: list[Sample] = []
    registry: list[SampleRegistryEntry] = []
    sample_by_candidate: dict[str, str] = {}
    for normalized, members in sorted(sample_groups.items()):
        sample_id = stable_id("SMP", document_id, normalized)
        evidence_ids = sorted(
            {str(eid) for row in members for eid in row.get("evidence_ids") or []}
        )
        code = sample_labels[normalized]
        source_basis = (
            "exact_sample_code"
            if (members[0].get("raw_payload") or {}).get("sample_code_raw")
            else "explicit_example_heading"
        )
        samples.append(
            Sample(
                sample_id=sample_id,
                document_id=document_id,
                sample_code=code,
                normalized_sample_code=normalized,
                creation_basis="exact_sample_code",
                evidence=[anchor(eid) for eid in evidence_ids],
                identity_evidence_ids=evidence_ids,
                canonical_sample_name=code,
                source_sample_label=code,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        )
        registry.append(
            SampleRegistryEntry(
                sample_id=sample_id,
                document_id=document_id,
                sample_code=code,
                normalized_sample_code=normalized,
                creation_basis="exact_sample_code",
                source_candidate_ids=sorted(str(row["candidate_id"]) for row in members),
                identity_evidence_ids=evidence_ids,
            )
        )
        for row in members:
            candidate_id = str(row["candidate_id"])
            sample_by_candidate[candidate_id] = sample_id
            resolutions[candidate_id] = CandidateResolutionRecord(
                resolution_id=stable_id("RES", document_id, candidate_id),
                document_id=document_id,
                candidate_id=candidate_id,
                candidate_type="sample_mention",
                status=ResolutionStatus.PROMOTED,
                disposition=f"deterministic_{source_basis}",
                formal_entity_type="Sample",
                formal_entity_id=sample_id,
                sample_id=sample_id,
                evidence_ids=list(row.get("evidence_ids") or []),
            )

    method_ids: dict[str, str] = {}
    method_by_candidate: dict[str, str] = {}
    methods: list[TestMethod] = []
    for row in sorted(rows, key=lambda item: str(item["candidate_id"])):
        if row["candidate_type"] != "test_method" or row["validation_status"] != "validated":
            continue
        payload = row.get("raw_payload") or {}
        method_code = payload.get("canonical_property_code") or row.get("canonical_field_code")
        if not method_code:
            continue
        key = _test_method_identity_key(payload, str(method_code))
        method_id = method_ids.get(key)
        if method_id is None:
            method_id = stable_id("TM", document_id, key)
            method_ids[key] = method_id
            evidence_ids = [str(eid) for eid in row.get("evidence_ids") or []]
            methods.append(
                TestMethod(
                    test_method_id=method_id,
                    document_id=document_id,
                    property_name=str(payload.get("property_name_raw") or method_code),
                    canonical_property_code=str(method_code),
                    conditioning_state=payload.get("conditioning_state"),
                    conditioning_medium=payload.get("conditioning_medium"),
                    conditioning_duration=payload.get("conditioning_duration"),
                    substrate_pair=list(payload.get("substrate_pair") or []),
                    test_rate=payload.get("test_rate"),
                    peel_angle=payload.get("peel_angle"),
                    test_temperature=payload.get("test_temperature"),
                    evidence=[anchor(eid) for eid in evidence_ids],
                    evidence_ids=evidence_ids,
                    field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
                    canonicalization_status="deterministic_exact_identity",
                )
            )
        candidate_id = str(row["candidate_id"])
        method_by_candidate[candidate_id] = method_id
        resolutions[candidate_id] = CandidateResolutionRecord(
            resolution_id=stable_id("RES", document_id, candidate_id),
            document_id=document_id,
            candidate_id=candidate_id,
            candidate_type="test_method",
            status=ResolutionStatus.PROMOTED,
            disposition=(
                "deterministic_exact_method_identity"
                if methods[-1].test_method_id == method_id
                else "duplicate_method_alias"
            ),
            formal_entity_type="TestMethod",
            formal_entity_id=method_id,
            test_method_id=method_id,
            evidence_ids=list(row.get("evidence_ids") or []),
        )

    facts: list[FormulationFact] = []
    for row in sorted(rows, key=lambda item: str(item["candidate_id"])):
        if row["candidate_type"] != "formulation_fact" or row["validation_status"] != "validated":
            continue
        dependencies = [
            sample_by_candidate.get(str(dep)) for dep in row["depends_on_candidate_ids"]
        ]
        sample_ids = sorted({value for value in dependencies if value})
        payload = row.get("raw_payload") or {}
        field_code = payload.get("canonical_field_code") or row.get("canonical_field_code")
        if len(sample_ids) != 1 or not field_code:
            continue
        candidate_id = str(row["candidate_id"])
        evidence_ids = [str(eid) for eid in row.get("evidence_ids") or []]
        raw_basis = payload.get("value_basis") or ValueBasis.AS_REPORTED.value
        basis = (
            ValueBasis(raw_basis)
            if raw_basis in {item.value for item in ValueBasis}
            else ValueBasis.AS_REPORTED
        )
        raw_value = payload.get("raw_value")
        missing_reason = (
            MissingReason(str(payload["missing_reason"]))
            if payload.get("missing_reason") in {item.value for item in MissingReason}
            else (MissingReason.NOT_REPORTED if raw_value is None else None)
        )
        fact = FormulationFact(
            fact_id=stable_id("FACT", candidate_id),
            document_id=document_id,
            sample_id=sample_ids[0],
            canonical_field_code=str(field_code),
            material_name_raw=payload.get("material_name_raw"),
            raw_value=raw_value,
            raw_unit=payload.get("raw_unit"),
            value_basis=basis,
            missing_reason=missing_reason,
            evidence_ids=evidence_ids,
            normalization_status=NormalizationStatus.NOT_REQUESTED,
        )
        facts.append(fact)
        for evidence_id in evidence_ids:
            anchor(evidence_id)
        resolutions[candidate_id] = CandidateResolutionRecord(
            resolution_id=stable_id("RES", document_id, candidate_id),
            document_id=document_id,
            candidate_id=candidate_id,
            candidate_type="formulation_fact",
            status=ResolutionStatus.PROMOTED,
            disposition="validated_exact_sample_dependency",
            formal_entity_type="FormulationFact",
            formal_entity_id=fact.fact_id,
            sample_id=sample_ids[0],
            evidence_ids=evidence_ids,
        )

    measurements: list[Measurement] = []
    for row in sorted(rows, key=lambda item: str(item["candidate_id"])):
        if row["candidate_type"] != "measurement" or row["validation_status"] != "validated":
            continue
        payload = row.get("raw_payload") or {}
        field_code = payload.get("canonical_property_code") or row.get("canonical_field_code")
        measurement_sample_ids = {
            value
            for dep in row["depends_on_candidate_ids"]
            if (value := sample_by_candidate.get(str(dep))) is not None
        }
        measurement_method_ids = {
            value
            for dep in row["depends_on_candidate_ids"]
            if (value := method_by_candidate.get(str(dep))) is not None
        }
        evidence_ids = [str(eid) for eid in row.get("evidence_ids") or []]
        if (
            len(measurement_sample_ids) != 1
            or len(measurement_method_ids) != 1
            or not field_code
            or not evidence_ids
        ):
            continue
        candidate_id = str(row["candidate_id"])
        sample_id = next(iter(measurement_sample_ids))
        method_id = next(iter(measurement_method_ids))
        raw_value = payload.get("raw_value")
        measurement = Measurement(
            measurement_id=stable_id("MEAS", candidate_id),
            document_id=document_id,
            sample_id=sample_id,
            test_method_id=method_id,
            property_name=str(payload.get("property_name_raw") or field_code),
            raw_value=raw_value,
            raw_unit=payload.get("raw_unit"),
            missing_reason=MissingReason.NOT_REPORTED if raw_value is None else None,
            measurement_scope="sample",
            evidence=anchor(evidence_ids[0]),
            evidence_ids=evidence_ids,
            canonical_property_code=str(field_code),
            normalization_status=NormalizationStatus.NOT_REQUESTED,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        measurements.append(measurement)
        resolutions[candidate_id] = CandidateResolutionRecord(
            resolution_id=stable_id("RES", document_id, candidate_id),
            document_id=document_id,
            candidate_id=candidate_id,
            candidate_type="measurement",
            status=ResolutionStatus.PROMOTED,
            disposition="validated_complete_dependency_chain",
            formal_entity_type="Measurement",
            formal_entity_id=measurement.measurement_id,
            sample_id=sample_id,
            test_method_id=method_id,
            evidence_ids=evidence_ids,
        )

    for row in sorted(rows, key=lambda item: str(item["candidate_id"])):
        candidate_id = str(row["candidate_id"])
        if candidate_id in resolutions:
            continue
        status = str(row["validation_status"])
        if status == "dropped":
            resolution_status = ResolutionStatus.DROPPED
            disposition = "stage3a_dropped_not_revived"
        elif status == "quarantined" or row["candidate_type"] == "measurement":
            resolution_status = ResolutionStatus.QUARANTINED
            disposition = "dependency_or_evidence_incomplete"
        else:
            resolution_status = ResolutionStatus.UNRESOLVED
            disposition = "deterministic_relation_not_proven"
        resolutions[candidate_id] = CandidateResolutionRecord(
            resolution_id=stable_id("RES", document_id, candidate_id),
            document_id=document_id,
            candidate_id=candidate_id,
            candidate_type=str(row["candidate_type"]),
            status=resolution_status,
            disposition=disposition,
            issue_codes=(
                [Stage3BIssueCode.MEASUREMENT_LINK_MISSING]
                if row["candidate_type"] == "measurement"
                else []
            ),
            evidence_ids=[str(eid) for eid in row.get("evidence_ids") or []],
            details={"stage3a_validation_status": status},
        )
        if row["candidate_type"] == "measurement":
            issues.append(
                ResolutionIssue(
                    issue_id=stable_id("ISS", document_id, candidate_id),
                    document_id=document_id,
                    issue_code=Stage3BIssueCode.MEASUREMENT_LINK_MISSING,
                    severity="warning",
                    message=(
                        "Measurement retained outside the formal package pending dependency review."
                    ),
                    candidate_id=candidate_id,
                    evidence_ids=[str(eid) for eid in row.get("evidence_ids") or []],
                )
            )

    return {
        "samples": samples,
        "registry": registry,
        "methods": methods,
        "facts": facts,
        "measurements": measurements,
        "resolutions": sorted(resolutions.values(), key=lambda item: item.candidate_id),
        "issues": sorted(issues, key=lambda item: item.issue_id),
        "anchors": sorted(anchors.values(), key=lambda item: str(item.evidence_id)),
        "candidate_by_id": by_id,
    }


def _run_document(settings: Settings, document_id: str) -> dict[str, Any]:
    stage3a, active, audit = _paths(settings, document_id)
    validation3a = validate_stage3a_artifact_set(stage3a)
    if not validation3a.get("valid"):
        raise Wave2Stage2Error(f"invalid Stage3A: {document_id}")
    rows = _jsonl(stage3a / "extraction_candidates.jsonl")
    artifacts = _load_stage2_artifacts(settings.literature_v2_stage2_root / "real" / document_id)
    builds = [_build(document_id, artifacts, rows) for _ in range(3)]
    hashes = [
        canonical_request_payload_hash(
            {
                key: [item.model_dump(mode="json") for item in value]
                for key, value in build.items()
                if key != "candidate_by_id"
            }
        )
        for build in builds
    ]
    if len(set(hashes)) != 1:
        raise Wave2Stage2Error(f"unstable Stage3B build: {document_id}")
    build = builds[0]
    active.mkdir(parents=True, exist_ok=True)
    package = DocumentPackage(
        package_id=stable_id("PKG", document_id),
        root_dir=Path("."),
        document=_document(document_id, artifacts),
        samples=build["samples"],
        formulation_facts=build["facts"],
        test_methods=build["methods"],
        measurements=build["measurements"],
        evidence_anchors=build["anchors"],
    )
    _write_jsonl_once(
        active / "sample_registry.jsonl",
        [item.model_dump(mode="json") for item in build["registry"]],
    )
    _write_jsonl_once(active / "sample_relations.jsonl", [])
    _write_jsonl_once(active / "experiment_series.jsonl", [])
    _write_jsonl_once(
        active / "candidate_resolution.jsonl",
        [item.model_dump(mode="json") for item in build["resolutions"]],
    )
    _write_jsonl_once(
        active / "resolution_issues.jsonl",
        [item.model_dump(mode="json") for item in build["issues"]],
    )
    _write_jsonl_once(active / "measurement_value_audit.jsonl", [])
    _write_once(
        active / "resolved_document_package.json", canonical_document_package_payload(package)
    )
    stage3a_report = _json(stage3a / "stage3a_report.json")
    metadata = {
        "document_id": document_id,
        "source_hash": stage3a_report["source_hash"],
        "stage2_artifact_version": stage3a_report["stage2_artifact_version"],
        "stage3a_artifact_version": stage3a_report["artifact_version"],
        "prompt_versions": {"relation_pack": "not_run_conservative_zero_call"},
        "routing_policy_version": stage3a_report["routing_policy_version"],
        "provider_provenance": "local_deterministic",
        "provider_runs": [],
        "patent_inheritance_status": "unresolved_not_materialized"
        if document_id.startswith("PAT-")
        else "not_applicable",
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
    status_counts = Counter(item.status.value for item in build["resolutions"])
    formal_counts = {
        "samples": len(build["samples"]),
        "formulation_facts": len(build["facts"]),
        "procedure_steps": 0,
        "test_methods": len(build["methods"]),
        "measurements": len(build["measurements"]),
        "aggregate_statistics": 0,
    }
    report = Stage3BReport(
        **metadata,
        status="resolved",
        sample_count_before_merge=sum(
            row["candidate_type"] == "sample_mention" and row["validation_status"] == "validated"
            for row in rows
        ),
        sample_count_after_merge=len(build["samples"]),
        experiment_series_count=0,
        relation_counts={},
        formal_counts=formal_counts,
        unresolved_count=status_counts[ResolutionStatus.UNRESOLVED.value],
        quarantined_count=status_counts[ResolutionStatus.QUARANTINED.value],
        conflict_count=0,
        orphan_measurement_count=0,
        journal_relation_path_validated=not document_id.startswith("PAT-"),
        warnings=[
            "Only exact, evidence-bound dependency chains were promoted; "
            "ambiguous relations remain review-bound."
        ],
        errors=[],
    )
    _write_once(active / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(active / "stage3b_report.json", report.model_dump(mode="json"))
    _write_once(
        active / "stage3b_checkpoint.json",
        {
            "version": VERSION,
            "document_id": document_id,
            "status": "complete",
            "provider_request_set_sha256": canonical_request_payload_hash([]),
            "cumulative_ledger": LEDGER,
            "stability_sha256": hashes[0],
        },
    )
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
    _write_once(
        active / "artifact_manifest.json",
        {
            "version": VERSION,
            "document_id": document_id,
            "revision": VERSION,
            "dependencies": {
                "stage3a_report_sha256": _sha(stage3a / "stage3a_report.json"),
                "stage3a_checkpoint_sha256": _sha(stage3a / "stage3a_checkpoint.json"),
                "relation_request_set_sha256": canonical_request_payload_hash([]),
            },
            "artifacts": {name: _sha(active / name) for name in names},
        },
    )
    validation = validate_stage3b_artifact_set(active)
    _write_once(active / "artifact_validation.json", validation)
    if not validation.get("valid"):
        raise Wave2Stage2Error(f"Stage3B invalid {document_id}: {validation}")
    pointer = {
        "document_id": document_id,
        "active_revision": VERSION,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "stage3b_report_sha256": _sha(active / "stage3b_report.json"),
        "stage3b_checkpoint_sha256": _sha(active / "stage3b_checkpoint.json"),
    }
    pointer_path = active.parents[2] / "stage3b_active_revision.json"
    if not pointer_path.exists() or pointer_path.read_bytes() != _bytes(pointer):
        _atomic(pointer_path, _bytes(pointer))
    audit.mkdir(parents=True, exist_ok=True)
    result = {
        "document_id": document_id,
        "status": "valid",
        "formal_counts": formal_counts,
        "candidate_statuses": dict(status_counts),
        "formal_measurement_orphan": 0,
        "provider_calls_added": 0,
        "validator": validation,
        "artifact_set_sha256": _tree_hash(active),
    }
    _write_once(audit / "closure_report.json", result)
    _write_once(
        audit / "stability_proof.json", {"stable": True, "run_sha256": hashes, "provider_calls": 0}
    )
    return result


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise Wave2Stage2Error("active run.lock exists")
    root = settings.project_root / "data/real_data/literature/11_scale_readiness" / VERSION
    root.mkdir(parents=True, exist_ok=True)
    if resume_only:
        report = _json(root / "closure_report.json")
        before = {
            document_id: row["artifact_set_sha256"]
            for document_id, row in report["documents"].items()
        }
        after: dict[str, str] = {}
        for document_id in DOCUMENTS:
            _, active, _ = _paths(settings, document_id)
            validation = validate_stage3b_artifact_set(active)
            if not validation.get("valid"):
                raise Wave2Stage2Error(f"Stage3B resume invalid: {document_id}")
            after[document_id] = _tree_hash(active)
        if before != after:
            raise Wave2Stage2Error("Stage3B artifacts changed during resume")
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
        "formal_totals": dict(
            sum((Counter(row["formal_counts"]) for row in documents.values()), Counter())
        ),
        "formal_measurement_orphan": 0,
        "provider_calls_added": 0,
        "ledger_before": LEDGER,
        "ledger_after": LEDGER,
        "next_gate": "deterministic Stage3C",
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
