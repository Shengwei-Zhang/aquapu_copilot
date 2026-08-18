"""Close LIT-839AB8306AF0 Stage 3A completeness without provider calls."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateValidationStatus,
    ExtractionCandidate,
    ExtractionCoverageReport,
    PackCoverage,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_recovery_completeness_r2 import _metadata
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _load_stage2_state,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set

VERSION = "production-batch1-wave1-lit839-completeness-closure-r1"
REVISION = VERSION
DOCUMENT_ID = "LIT-839AB8306AF0"
SOURCE_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_post_combined_execution_r1"
)
PLAN_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_post_combined_remediation_r1"
)
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_lit839_completeness_closure_r1"
)
BASELINE = {"billable_calls": 291, "input_tokens": 3_081_834, "output_tokens": 576_312}


class LIT839CompletenessClosureError(RuntimeError):
    """The immutable zero-call closure cannot be completed safely."""


def _canonical_bytes(value: Any) -> bytes:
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
    content = _canonical_bytes(value)
    if path.exists() and path.read_bytes() != content:
        raise LIT839CompletenessClosureError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_canonical_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise LIT839CompletenessClosureError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise LIT839CompletenessClosureError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tree_hash(root: Path) -> str:
    rows = [
        {"path": str(path.relative_to(root)), "sha256": _sha(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "run.lock"
    ]
    return canonical_request_payload_hash(rows)


def _roots(settings: Settings) -> tuple[Path, Path, Path]:
    return (
        settings.project_root / SOURCE_REL,
        settings.project_root / PLAN_REL,
        settings.project_root / OUTPUT_REL,
    )


def _gate(settings: Settings) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    source, plan, _ = _roots(settings)
    ledger = _json(source / "cumulative_ledger.json")
    if ledger.get("cumulative") != BASELINE:
        raise LIT839CompletenessClosureError("cumulative ledger changed")
    report = _json(source / "execution_report.json")
    if report.get("cumulative_ledger") != BASELINE:
        raise LIT839CompletenessClosureError("execution report ledger changed")
    candidates = _jsonl(source / "stage3a_immutable_candidate_snapshot.jsonl")
    issues = _jsonl(source / "stage3a_extraction_issues.jsonl")
    manifest = _json(source / "stage3a_immutable_candidate_snapshot_manifest.json")
    if len(candidates) != 55 or manifest.get("candidate_count") != 55:
        raise LIT839CompletenessClosureError("immutable candidate count changed")
    if _sha(source / "stage3a_immutable_candidate_snapshot.jsonl") != manifest.get(
        "candidate_snapshot_sha256"
    ):
        raise LIT839CompletenessClosureError("immutable candidate snapshot changed")
    ids: dict[str, str] = {}
    for row in candidates:
        candidate = ExtractionCandidate.model_validate(row)
        digest = canonical_request_payload_hash(candidate.model_dump(mode="json"))
        previous = ids.setdefault(candidate.candidate_id, digest)
        if previous != digest:
            raise LIT839CompletenessClosureError("same-ID/different-payload")
    terminal = _jsonl(plan / "ambiguity_terminal_dispositions.jsonl")
    if any(row.get("provider_ready") for row in terminal):
        raise LIT839CompletenessClosureError("terminal ambiguity became provider-ready")
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise LIT839CompletenessClosureError("active run.lock exists")
    _, loaded = _load_stage2_state(settings)
    artifacts = loaded[DOCUMENT_ID]
    return artifacts, candidates, issues


def _candidate_evidence(row: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for field in (
        "evidence_ids",
        "cell_evidence_ids",
        "row_header_evidence_ids",
        "column_header_evidence_ids",
    ):
        values.update(str(value) for value in row.get(field) or [])
    return values


def _build_completeness(
    artifacts: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    unresolved_packs = {
        "CTX-AF2C1E2EAB6EA2C50588",
        "CTX-EF94DC9A1FF1E63ECB45",
        "CTX-4DAE3698F045DAF8725B",
        "CTX-975F0F50460665FA242E",
        "CTX-CB980C6E0734D8691A26",
    }
    extracted_packs = {
        "CTX-AEF310AA22545A7BF850",
        "CTX-56D1C214F88E2B8A6397",
        "CTX-F83A82C0496294113503",
        "CTX-7B1685213012725A58FD",
    }
    context_only_packs = {
        "CTX-452439CDBFD3D00C7FF3",
        "CTX-3C2DA3D631C092D60D87",
    }
    packs = sorted(artifacts["candidate_context_packs"], key=lambda row: row["context_pack_id"])
    pack_ids = {str(row["context_pack_id"]) for row in packs}
    if pack_ids != unresolved_packs | extracted_packs | context_only_packs:
        raise LIT839CompletenessClosureError("Stage2 context-pack set changed")
    bindings: dict[str, set[str]] = defaultdict(set)
    statuses: dict[str, set[str]] = defaultdict(set)
    pack_candidate_count: Counter[str] = Counter()
    for row in candidates:
        candidate_id = str(row["candidate_id"])
        pack_candidate_count[str(row["context_pack_id"])] += 1
        for evidence_id in _candidate_evidence(row):
            bindings[evidence_id].add(candidate_id)
            statuses[evidence_id].add(str(row["validation_status"]))
    evidence_rows: dict[str, dict[str, Any]] = {}
    units: list[dict[str, Any]] = []
    for pack in packs:
        pack_id = str(pack["context_pack_id"])
        if pack_id in unresolved_packs:
            pack_disposition = "unresolved_for_review"
        elif pack_id in extracted_packs:
            pack_disposition = "covered_by_local_extraction"
        else:
            pack_disposition = "context_only"
        evidence_ids = sorted(str(value) for value in pack.get("evidence_ids") or [])
        unit_id = "PYCOMP-" + hashlib.sha256(
            f"{DOCUMENT_ID}|{pack_id}|{pack_disposition}".encode()
        ).hexdigest()[:20].upper()
        units.append(
            {
                "execution_id": unit_id,
                "document_id": DOCUMENT_ID,
                "context_pack_id": pack_id,
                "terminal_status": "python_covered",
                "disposition": pack_disposition,
                "candidate_count": pack_candidate_count[pack_id],
                "evidence_count": len(evidence_ids),
                "provider_ready": False,
                "dependency_sha256": canonical_request_payload_hash(
                    {
                        "context_pack_id": pack_id,
                        "evidence_ids": evidence_ids,
                        "candidate_snapshot_sha256": canonical_request_payload_hash(candidates),
                    }
                ),
            }
        )
        for evidence_id in evidence_ids:
            current = evidence_rows.setdefault(
                evidence_id,
                {
                    "document_id": DOCUMENT_ID,
                    "evidence_id": evidence_id,
                    "disposition": "context_only",
                    "candidate_ids": [],
                    "candidate_validation_statuses": [],
                    "context_pack_ids": [],
                    "rule": "python-evidence-disposition-v1",
                },
            )
            current["context_pack_ids"] = sorted(
                set(current["context_pack_ids"]) | {pack_id}
            )
            if bindings[evidence_id]:
                current["disposition"] = "supports_existing_candidate"
                current["candidate_ids"] = sorted(bindings[evidence_id])
                current["candidate_validation_statuses"] = sorted(statuses[evidence_id])
            elif pack_id in unresolved_packs and current["disposition"] == "context_only":
                current["disposition"] = "unresolved_for_review"
    evidence = [evidence_rows[key] for key in sorted(evidence_rows)]
    expected = {
        str(evidence_id)
        for pack in packs
        for evidence_id in pack.get("evidence_ids") or []
    }
    if {row["evidence_id"] for row in evidence} != expected:
        raise LIT839CompletenessClosureError("evidence disposition coverage changed")
    pack_coverage = [
        {
            "context_pack_id": row["context_pack_id"],
            "extractor_kind": Stage3AExtractorKind.COMPLETENESS_AUDIT.value,
            "processed": True,
            "candidate_count": row["candidate_count"],
            "notes": row["disposition"],
        }
        for row in units
    ]
    return {
        "units": units,
        "evidence": evidence,
        "pack_coverage": pack_coverage,
        "provider_units": [],
        "missed_evidence_ids": [],
        "disposition_counts": dict(
            sorted(Counter(row["disposition"] for row in evidence).items())
        ),
    }


def _freeze_inputs(
    settings: Settings, artifacts: dict[str, Any], candidates: list[dict[str, Any]]
) -> dict[str, Any]:
    source, plan, _ = _roots(settings)
    stage2_pointer = (
        settings.project_root
        / "data/real_data/literature/03_stage2/documents/real"
        / DOCUMENT_ID
        / "stage2_active_revision.json"
    )
    return {
        "version": VERSION,
        "status": "valid",
        "document_id": DOCUMENT_ID,
        "ledger": BASELINE,
        "provider_calls_during_freeze": 0,
        "source_sha256": {
            "execution_report": _sha(source / "execution_report.json"),
            "execution_checkpoint": _sha(source / "execution_checkpoint.json"),
            "candidate_snapshot": _sha(source / "stage3a_immutable_candidate_snapshot.jsonl"),
            "candidate_snapshot_manifest": _sha(
                source / "stage3a_immutable_candidate_snapshot_manifest.json"
            ),
            "issues": _sha(source / "stage3a_extraction_issues.jsonl"),
            "cumulative_ledger": _sha(source / "cumulative_ledger.json"),
            "routing_log": _sha(source / "routing" / "routing_usage.csv"),
            "ambiguity_dispositions": _sha(plan / "ambiguity_terminal_dispositions.jsonl"),
            "stage2_active_pointer": _sha(stage2_pointer),
            "stage2_artifact_set": canonical_request_payload_hash(artifacts),
            "candidate_payload_set": canonical_request_payload_hash(candidates),
        },
    }


def _write_active_revision(
    settings: Settings,
    *,
    artifacts: dict[str, Any],
    candidates: list[dict[str, Any]],
    issues: list[dict[str, Any]],
    completeness: dict[str, Any],
    input_snapshot: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    source, _, output_root = _roots(settings)
    active = (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / REVISION
        / "active_artifacts"
    )
    active.mkdir(parents=True, exist_ok=True)
    candidate_models = [ExtractionCandidate.model_validate(row) for row in candidates]
    statuses = Counter(row.validation_status.value for row in candidate_models)
    types = Counter(row.candidate_type.value for row in candidate_models)
    coverage = ExtractionCoverageReport(
        document_id=DOCUMENT_ID,
        primary_pack_count=len(completeness["units"]),
        processed_primary_pack_count=len(completeness["units"]),
        data_table_count=len(artifacts["table_semantics"]),
        table_row_coverage=[],
        pack_coverage=[PackCoverage.model_validate(row) for row in completeness["pack_coverage"]],
        completeness_audit_ran=True,
        completeness_repair_count=0,
        missed_evidence_ids=[],
    )
    metadata = _metadata(DOCUMENT_ID, artifacts)
    results = _jsonl(source / "execution_results.jsonl")
    stage3a_results = [row for row in results if str(row["execution_id"]).startswith("S3A-")]
    provider_runs = [run for row in stage3a_results for run in row.get("provider_runs") or []]
    metadata["provider_runs"] = provider_runs
    usage = Stage3AUsageReport(
        **metadata,
        provider_calls=len(stage3a_results),
        real_provider_calls=len(stage3a_results),
        cache_hits=sum(bool(row.get("cache_hit")) for row in stage3a_results),
        input_tokens=sum(int(run.get("input_tokens") or 0) for run in provider_runs),
        output_tokens=sum(int(run.get("output_tokens") or 0) for run in provider_runs),
        failures=0,
        routes=["pro/disabled"] * len(stage3a_results),
        maximum_full_request_tokens=max(
            [int(run.get("full_request_token_estimate") or 0) for run in provider_runs] or [0]
        ),
        soft_limit_exceeded_count=sum(
            bool(run.get("soft_limit_exceeded")) for run in provider_runs
        ),
        mock_calls=0,
        fallback_calls=0,
    )
    report = Stage3AReport(
        **metadata,
        status="extracted",
        candidate_counts=dict(sorted(types.items())),
        validated_count=statuses[CandidateValidationStatus.VALIDATED.value],
        unmapped_count=statuses[CandidateValidationStatus.UNMAPPED.value],
        dropped_count=statuses[CandidateValidationStatus.DROPPED.value],
        quarantined_count=statuses[CandidateValidationStatus.QUARANTINED.value],
        conflict_count=statuses[CandidateValidationStatus.CONFLICT.value],
        unresolved_count=statuses[CandidateValidationStatus.UNRESOLVED.value],
        duplicate_count=statuses[CandidateValidationStatus.DUPLICATE.value],
        disposition_counts=dict(
            sorted(
                Counter(
                    row.disposition.value if row.disposition else "none"
                    for row in candidate_models
                ).items()
            )
        ),
        checkpoint_hits=0,
        completeness_repair_count=0,
        warnings=[
            "five Stage2 context packs remain unresolved_for_review",
            "24 Measurement candidates remain quarantined; no formal package is created in Stage3A",
        ],
        errors=[],
    )
    _write_jsonl_once(active / "extraction_candidates.jsonl", candidates)
    _write_jsonl_once(active / "extraction_issues.jsonl", issues)
    _write_jsonl_once(active / "evidence_dispositions.jsonl", completeness["evidence"])
    _write_once(active / "extraction_coverage.json", coverage.model_dump(mode="json"))
    _write_once(active / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(active / "stage3a_report.json", report.model_dump(mode="json"))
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
        "document_id": DOCUMENT_ID,
        "revision": REVISION,
        "status": "active",
        "dependency_sha256": {
            "stage2_artifact_set": input_snapshot["source_sha256"]["stage2_artifact_set"],
            "immutable_candidate_snapshot": input_snapshot["source_sha256"]["candidate_snapshot"],
            "python_completeness": _sha(output_root / "completeness_plan.json"),
        },
        "artifacts": {name: {"path": name, "sha256": _sha(active / name)} for name in core},
    }
    _write_once(active / "artifact_manifest.json", manifest)
    checkpoint = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "complete",
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "immutable_candidate_snapshot_sha256": input_snapshot["source_sha256"][
            "candidate_snapshot"
        ],
        "evidence_disposition_sha256": _sha(active / "evidence_dispositions.jsonl"),
        "artifacts": {
            name: {"path": name, "sha256": _sha(active / name)}
            for name in (*core, "artifact_manifest.json")
        },
    }
    _write_once(active / "stage3a_checkpoint.json", checkpoint)
    validation = validate_stage3a_artifact_set(active)
    _write_once(active / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise LIT839CompletenessClosureError(
            f"Stage3A validator failed: {validation['issues']}"
        )
    pointer = {
        "document_id": DOCUMENT_ID,
        "active_revision": REVISION,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "stage3a_report_sha256": _sha(active / "stage3a_report.json"),
        "stage3a_checkpoint_sha256": _sha(active / "stage3a_checkpoint.json"),
    }
    _write_once(active.parent.parent / "stage3a_active_revision.json", pointer)
    return active, validation


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    artifacts, candidates, issues = _gate(settings)
    _, _, output = _roots(settings)
    completeness_runs = [_build_completeness(artifacts, candidates) for _ in range(3)]
    run_hashes = [canonical_request_payload_hash(row) for row in completeness_runs]
    if len(set(run_hashes)) != 1:
        raise LIT839CompletenessClosureError("three-run completeness plan is unstable")
    completeness = completeness_runs[0]
    input_snapshot = _freeze_inputs(settings, artifacts, candidates)
    plan = {
        "version": VERSION,
        "status": "python_only_complete",
        "document_id": DOCUMENT_ID,
        "candidate_snapshot_sha256": input_snapshot["source_sha256"]["candidate_snapshot"],
        "total_units": len(completeness["units"]),
        "python_covered_units": len(completeness["units"]),
        "provider_ready_units": 0,
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "missed_evidence_ids": [],
        "evidence_disposition_count": len(completeness["evidence"]),
        "disposition_counts": completeness["disposition_counts"],
        "same_wave_dependency": 0,
        "provider_calls_authorized": 0,
    }
    budget = {
        "version": VERSION,
        "status": "no_provider_budget_required",
        "baseline": BASELINE,
        "provider_units": 0,
        "serialized_input_tokens": 0,
        "configured_output_tokens": 0,
        "suggested_cumulative_hard_cap": BASELINE,
    }
    if resume_only:
        before = _tree_hash(output)
        active = (
            settings.literature_v2_stage3a_root
            / "real"
            / DOCUMENT_ID
            / "revisions"
            / REVISION
            / "active_artifacts"
        )
        validation = validate_stage3a_artifact_set(active)
        after = _tree_hash(output)
        proof = {
            "version": VERSION,
            "resumed": before == after and validation["valid"],
            "provider_calls_added": 0,
            "ledger_before": BASELINE,
            "ledger_after": BASELINE,
            "closure_sha256_before": before,
            "closure_sha256_after": after,
            "unchanged": before == after,
            "active_validation": validation,
        }
        _write_once(output / "resume_proof.json", proof)
        return proof
    _write_once(output / "input_snapshot.json", input_snapshot)
    _write_jsonl_once(output / "completeness_units.jsonl", completeness["units"])
    _write_jsonl_once(output / "evidence_dispositions.jsonl", completeness["evidence"])
    _write_once(output / "completeness_plan.json", plan)
    _write_once(output / "budget_proposal.json", budget)
    stability = {
        "version": VERSION,
        "stable": len(set(run_hashes)) == 1,
        "run_sha256": run_hashes,
        "provider_calls": 0,
        "ledger_unchanged": True,
        "candidate_snapshot_sha256": input_snapshot["source_sha256"]["candidate_snapshot"],
    }
    _write_once(output / "stability_proof.json", stability)
    active, validation = _write_active_revision(
        settings,
        artifacts=artifacts,
        candidates=candidates,
        issues=issues,
        completeness=completeness,
        input_snapshot=input_snapshot,
    )
    closure = {
        "version": VERSION,
        "status": "stage3a_complete",
        "document_id": DOCUMENT_ID,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "ledger": BASELINE,
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(
            sorted(Counter(row["candidate_type"] for row in candidates).items())
        ),
        "validation_status_counts": dict(
            sorted(Counter(row["validation_status"] for row in candidates).items())
        ),
        "evidence_disposition_count": len(completeness["evidence"]),
        "missed_evidence_count": 0,
        "python_completeness_units": len(completeness["units"]),
        "provider_completeness_units": 0,
        "formal_package_created": False,
        "formal_measurement_orphan": 0,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "active_validation": validation,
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
