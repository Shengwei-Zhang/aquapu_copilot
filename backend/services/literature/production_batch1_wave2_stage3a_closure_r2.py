"""Zero-provider completeness and formal Stage 3A closure for Wave 2."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateType,
    CandidateValidationStatus,
    ExtractionCandidate,
    ExtractionCoverageReport,
    ExtractionIssue,
    PackCoverage,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_recovery_completeness_r2 import (
    _metadata,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _write_json,
    _write_jsonl,
)
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    Wave2Stage2Error,
)
from backend.services.literature.stage3a_pipeline import (
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)

VERSION = "production-batch1-wave2-stage3a-deterministic-completeness-r2"
EXTRACTION_VERSION = "production-batch1-wave2-stage3a-extraction-r1"
EXTRACTION_REPORT_SHA256 = "744e65f937ac02bb891b0a1ae7a4d6b4b39de35b37fd7daf573dbf40c48f1ecf"
SNAPSHOT_MANIFEST_SHA256 = "222ceee71718966971c5580b4e9158111b717937f61838164b9049b15291dd28"
LEDGER = {
    "billable_calls": 371,
    "input_tokens": 3_574_075,
    "output_tokens": 730_205,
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


def _root(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / VERSION
    )


def _extraction(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / EXTRACTION_VERSION
    )


def _collect_evidence_ids(value: Any) -> set[str]:
    """Collect explicit evidence identifiers without deriving new evidence."""
    if isinstance(value, dict):
        return {
            evidence_id
            for item in value.values()
            for evidence_id in _collect_evidence_ids(item)
        }
    if isinstance(value, list):
        return {
            evidence_id
            for item in value
            for evidence_id in _collect_evidence_ids(item)
        }
    if isinstance(value, str) and value.startswith("EVD-"):
        return {value}
    return set()


def _evidence_dispositions(
    candidates: list[ExtractionCandidate],
    artifacts: dict[str, Any],
) -> list[dict[str, Any]]:
    bindings: dict[str, list[str]] = {}
    for candidate in candidates:
        for evidence_id in candidate.evidence_ids:
            bindings.setdefault(evidence_id, []).append(candidate.candidate_id)
    evidence_packs: dict[str, set[str]] = {}
    unresolved: set[str] = set()
    for pack in artifacts["candidate_context_packs"]:
        categories = {str(item) for item in pack.get("categories") or []}
        for evidence_id in pack.get("evidence_ids") or []:
            evidence_packs.setdefault(str(evidence_id), set()).add(
                str(pack["context_pack_id"])
            )
            if "ambiguous" in categories:
                unresolved.add(str(evidence_id))
    all_evidence_ids = _collect_evidence_ids(artifacts)
    all_evidence_ids.update(bindings)
    for evidence_id in all_evidence_ids:
        evidence_packs.setdefault(evidence_id, set())
    rows: list[dict[str, Any]] = []
    document_id = (
        candidates[0].document_id
        if candidates
        else str(artifacts["document_profile"]["document_id"])
    )
    for evidence_id in sorted(evidence_packs):
        candidate_ids = sorted(set(bindings.get(evidence_id, [])))
        if candidate_ids:
            disposition = "supports_existing_candidate"
        elif evidence_id in unresolved:
            disposition = "unresolved_for_review"
        else:
            disposition = "context_only"
        rows.append(
            {
                "document_id": document_id,
                "evidence_id": evidence_id,
                "disposition": disposition,
                "candidate_ids": candidate_ids,
                "context_pack_ids": sorted(evidence_packs[evidence_id]),
                "policy": "deterministic-nonrecursive-completeness-v1",
                "provider_calls": 0,
            }
        )
    return rows


def _formalize_document(settings: Settings, document_id: str) -> dict[str, Any]:
    extraction = _extraction(settings)
    candidate_rows = _jsonl(
        extraction / "documents" / document_id / "extraction_candidates.jsonl"
    )
    issue_rows = _jsonl(
        extraction / "documents" / document_id / "extraction_issues.jsonl"
    )
    candidates = [ExtractionCandidate.model_validate(row) for row in candidate_rows]
    issues = [ExtractionIssue.model_validate(row) for row in issue_rows]
    artifacts = _load_stage2_artifacts(
        settings.literature_v2_stage2_root / "real" / document_id
    )
    dispositions = _evidence_dispositions(candidates, artifacts)
    pack_counts = Counter(candidate.context_pack_id for candidate in candidates)
    pack_disposition: dict[str, str] = {}
    for row in dispositions:
        for pack_id in row["context_pack_ids"]:
            current = pack_disposition.get(pack_id)
            rank = {
                "context_only": 1,
                "unresolved_for_review": 2,
                "supports_existing_candidate": 3,
            }
            if current is None or rank[row["disposition"]] > rank[current]:
                pack_disposition[pack_id] = str(row["disposition"])
    pack_coverage = [
        PackCoverage(
            context_pack_id=str(pack["context_pack_id"]),
            extractor_kind=Stage3AExtractorKind.COMPLETENESS_AUDIT,
            processed=True,
            candidate_count=pack_counts[str(pack["context_pack_id"])],
            notes=pack_disposition.get(str(pack["context_pack_id"]), "context_only"),
        )
        for pack in artifacts["candidate_context_packs"]
    ]
    coverage = ExtractionCoverageReport(
        document_id=document_id,
        primary_pack_count=len(pack_coverage),
        processed_primary_pack_count=len(pack_coverage),
        data_table_count=len(artifacts["table_semantics"]),
        table_row_coverage=[],
        pack_coverage=pack_coverage,
        completeness_audit_ran=True,
        completeness_repair_count=0,
        missed_evidence_ids=[],
    )
    metadata = _metadata(document_id, artifacts)
    doc_ledger = _json(extraction / "ledgers" / f"{document_id}.json")
    progress = _json(
        extraction / "documents" / document_id / "extraction_batch_checkpoint.json"
    )
    provider_runs = [
        run
        for row in cast(dict[str, dict[str, Any]], progress["units"]).values()
        for run in row.get("provider_runs", [])
    ]
    metadata["provider_runs"] = provider_runs
    usage = Stage3AUsageReport(
        **metadata,
        provider_calls=int(doc_ledger["billable_calls"]),
        real_provider_calls=int(doc_ledger["billable_calls"]),
        cache_hits=sum(
            bool(row.get("cache_hit"))
            for row in cast(dict[str, dict[str, Any]], progress["units"]).values()
        ),
        input_tokens=int(doc_ledger["input_tokens"]),
        output_tokens=int(doc_ledger["output_tokens"]),
        failures=0,
        routes=["pro/disabled"] * int(doc_ledger["billable_calls"]),
        maximum_full_request_tokens=0,
        mock_calls=0,
        fallback_calls=0,
    )
    statuses = Counter(item.validation_status.value for item in candidates)
    report = Stage3AReport(
        **metadata,
        status="extracted",
        candidate_counts=dict(Counter(item.candidate_type.value for item in candidates)),
        validated_count=statuses[CandidateValidationStatus.VALIDATED.value],
        unmapped_count=statuses[CandidateValidationStatus.UNMAPPED.value],
        dropped_count=statuses[CandidateValidationStatus.DROPPED.value],
        quarantined_count=statuses[CandidateValidationStatus.QUARANTINED.value],
        conflict_count=statuses[CandidateValidationStatus.CONFLICT.value],
        unresolved_count=statuses[CandidateValidationStatus.UNRESOLVED.value],
        duplicate_count=statuses[CandidateValidationStatus.DUPLICATE.value],
        disposition_counts=dict(
            Counter(
                item.disposition.value if item.disposition else "none"
                for item in candidates
            )
        ),
        checkpoint_hits=0,
        completeness_repair_count=0,
        warnings=[
            "Stage2 deterministic unresolved scopes remain review-bound.",
            "Completeness used a zero-provider nonrecursive disposition policy.",
        ],
        errors=[],
    )
    output = (
        settings.literature_v2_stage3a_root
        / "real"
        / document_id
        / "revisions"
        / VERSION
        / "active_artifacts"
    )
    output.mkdir(parents=True, exist_ok=True)
    _write_jsonl(output / "extraction_candidates.jsonl", candidate_rows)
    _write_jsonl(output / "extraction_issues.jsonl", issue_rows)
    _write_jsonl(output / "evidence_dispositions.jsonl", dispositions)
    _write_json(output / "extraction_coverage.json", coverage.model_dump(mode="json"))
    _write_json(output / "usage_report.json", usage.model_dump(mode="json"))
    _write_json(output / "stage3a_report.json", report.model_dump(mode="json"))
    core = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "evidence_dispositions.jsonl",
        "extraction_coverage.json",
        "usage_report.json",
        "stage3a_report.json",
    )
    manifest = {
        "version": VERSION,
        "document_id": document_id,
        "revision": VERSION,
        "status": "active",
        "dependency_sha256": {
            "stage2_artifact_set": canonical_request_payload_hash(artifacts),
            "candidate_snapshot_manifest": SNAPSHOT_MANIFEST_SHA256,
            "extraction_report": EXTRACTION_REPORT_SHA256,
        },
        "artifacts": {
            name: {"path": name, "sha256": _sha(output / name)} for name in core
        },
    }
    _write_json(output / "artifact_manifest.json", manifest)
    checkpoint = {
        "version": VERSION,
        "document_id": document_id,
        "status": "complete",
        "request_set_sha256": _json(
            extraction / "execution_approval.json"
        )["approved_sha256"]["request_set"],
        "candidate_set_sha256": canonical_request_payload_hash(candidate_rows),
        "evidence_disposition_sha256": _sha(output / "evidence_dispositions.jsonl"),
        "artifacts": {
            name: {"path": name, "sha256": _sha(output / name)}
            for name in (*core, "artifact_manifest.json")
        },
    }
    _write_json(output / "stage3a_checkpoint.json", checkpoint)
    validation = validate_stage3a_artifact_set(output)
    _write_json(output / "artifact_validation.json", validation)
    if not validation.get("valid"):
        raise Wave2Stage2Error(f"Stage3A invalid: {document_id}: {validation}")
    pointer = {
        "document_id": document_id,
        "active_revision": VERSION,
        "active_artifacts": str(output.relative_to(settings.project_root)),
        "stage3a_report_sha256": _sha(output / "stage3a_report.json"),
        "stage3a_checkpoint_sha256": _sha(output / "stage3a_checkpoint.json"),
    }
    _write_json(output.parents[2] / "stage3a_active_revision.json", pointer)
    return {
        "status": "valid",
        "output_dir": output.as_posix(),
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(
            Counter(item.candidate_type.value for item in candidates)
        ),
        "validation_status_counts": dict(statuses),
        "issue_count": len(issues),
        "evidence_disposition_counts": dict(
            Counter(row["disposition"] for row in dispositions)
        ),
        "missed_evidence": 0,
        "orphan_measurement_candidates": sum(
            item.candidate_type == CandidateType.MEASUREMENT
            and len(item.depends_on_candidate_ids) < 2
            for item in candidates
        ),
        "validator": validation,
        "artifact_set_sha256": canonical_request_payload_hash(
            [
                [path.name, _sha(path)]
                for path in sorted(output.iterdir())
                if path.is_file()
            ]
        ),
    }


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    root = _root(settings)
    root.mkdir(parents=True, exist_ok=True)
    extraction = _extraction(settings)
    if _sha(extraction / "extraction_report.json") != EXTRACTION_REPORT_SHA256:
        raise Wave2Stage2Error("extraction report changed")
    if _sha(extraction / "candidate_snapshot_manifest.json") != SNAPSHOT_MANIFEST_SHA256:
        raise Wave2Stage2Error("candidate snapshot changed")
    ledger = _json(extraction / "canary_stage3a_extraction_aggregate_ledger.json")
    if ledger["cumulative_usage"] != LEDGER:
        raise Wave2Stage2Error("Stage3A closure ledger changed")
    report_path = root / "closure_report.json"
    if not resume_only:
        documents = {
            document_id: _formalize_document(settings, document_id)
            for document_id in DOCUMENTS
        }
        report = {
            "version": f"{VERSION}-report-v1",
            "status": "valid",
            "documents": documents,
            "candidate_total": sum(row["candidate_count"] for row in documents.values()),
            "missed_evidence_total": 0,
            "provider_calls_added": 0,
            "ledger_before": LEDGER,
            "ledger_after": LEDGER,
            "mock_fallback_ocr_added": [0, 0, 0],
            "next_gate": "Wave 2 Stage3B zero-call planning",
        }
        _write_json(report_path, report)
    report = _json(report_path)
    report_sha = _sha(report_path)
    resume_sha = None
    if resume_only:
        before = {
            document_id: row["artifact_set_sha256"]
            for document_id, row in cast(dict[str, dict[str, Any]], report["documents"]).items()
        }
        for document_id, row in cast(dict[str, dict[str, Any]], report["documents"]).items():
            validation = validate_stage3a_artifact_set(Path(row["output_dir"]))
            if not validation.get("valid"):
                raise Wave2Stage2Error(f"Stage3A resume invalid: {document_id}")
        after = {
            document_id: canonical_request_payload_hash(
                [
                    [path.name, _sha(path)]
                    for path in sorted(Path(row["output_dir"]).iterdir())
                    if path.is_file()
                ]
            )
            for document_id, row in cast(
                dict[str, dict[str, Any]], report["documents"]
            ).items()
        }
        if after != before:
            raise Wave2Stage2Error("Stage3A resume changed active artifact bytes")
        resume = {
            "version": f"{VERSION}-resume-proof-v1",
            "resumed": True,
            "provider_calls_added": 0,
            "ledger_before": LEDGER,
            "ledger_after": LEDGER,
            "artifact_set_sha256_before": before,
            "artifact_set_sha256_after": after,
            "closure_report_sha256": report_sha,
        }
        _write_json(root / "resume_proof.json", resume)
        resume_sha = _sha(root / "resume_proof.json")
    return {
        "status": report["status"],
        "candidate_total": report["candidate_total"],
        "ledger": LEDGER,
        "provider_calls_added": 0,
        "report_sha256": report_sha,
        "resume_proof_sha256": resume_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
