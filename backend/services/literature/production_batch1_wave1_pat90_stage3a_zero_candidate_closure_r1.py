"""Close PAT-90CA31F13A9A Stage 3A with explicit zero-candidate dispositions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    ExtractionCoverageReport,
    ExtractionIssue,
    IssueCode,
    PackCoverage,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.canary_stage3a_recovery_completeness_r2 import _metadata
from backend.services.literature.production_batch1_wave1_pat90_stage3a_zero_call_plan_r1 import (
    BASELINE,
    DOCUMENT_ID,
    EXPECTED_CONTEXTS,
)
from backend.services.literature.production_batch1_wave1_pat90_stage3a_zero_call_plan_r1 import (
    _freeze as freeze_plan_inputs,
)
from backend.services.literature.production_batch1_wave1_pat90_stage3a_zero_call_plan_r1 import (
    _paths as plan_paths,
)
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _load_stage2_state,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set

VERSION = "production-batch1-wave1-pat90-stage3a-zero-candidate-closure-r1"
REVISION = VERSION
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production-batch1-wave1-pat90-stage3a-zero-candidate-closure-r1"
)
PLAN_SHA256 = {
    "patent_stage3a_input_snapshot.json": (
        "7f06bc27d75f139f6bf5a214381bf1e61dceef8151fc8c5793ff017d8c1ed6a5"
    ),
    "patent_stage3a_context_matrix.json": (
        "c1c9ffb2c531c0fd7e2ff72e4c936f9b76ee9155010ff2f58c110b7be7371324"
    ),
    "patent_stage3a_execution_proposal.json": (
        "8b2df7946720b53232674168c4df897079da9740c88cb3601479547dca81da7e"
    ),
    "patent_stage3a_budget_proposal.json": (
        "66342623c325cefc17b7472b5e00d45651df1890b572a4a340cf1b27dd039f53"
    ),
    "patent_stage3a_stability_proof.json": (
        "d176da9a54dc4ba32a94cac7cd19232273a3a221fcd80ba47a7d707d5cd1abf8"
    ),
    "artifact_manifest.json": (
        "fe3cc07b87ba484819e8ca87cb5bddecd07ae70a0fe29157ca46c66cac54ad9b"
    ),
}


class PAT90Stage3AClosureError(RuntimeError):
    """The immutable zero-candidate closure cannot be completed safely."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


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
        raise PAT90Stage3AClosureError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise PAT90Stage3AClosureError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PAT90Stage3AClosureError(f"expected object: {path}")
    return cast(dict[str, Any], value)


def _tree_hash(root: Path) -> str:
    rows = [
        {"path": path.relative_to(root).as_posix(), "sha256": _sha(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "run.lock"
    ]
    return canonical_request_payload_hash(rows)


def _gate(settings: Settings) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    paths = plan_paths(settings)
    plan_root = paths["output"]
    for name, expected in PLAN_SHA256.items():
        path = plan_root / name
        if not path.is_file() or _sha(path) != expected:
            raise PAT90Stage3AClosureError(f"frozen plan changed: {name}")
    proposal = _json(plan_root / "patent_stage3a_execution_proposal.json")
    if proposal.get("status") != "awaiting_explicit_zero_candidate_closure_approval":
        raise PAT90Stage3AClosureError("unexpected plan status")
    if proposal.get("provider_ready_unit_count") != 0:
        raise PAT90Stage3AClosureError("plan unexpectedly contains provider units")
    frozen, packs = freeze_plan_inputs(paths)
    if frozen.get("ledger") != BASELINE or len(packs) != 4:
        raise PAT90Stage3AClosureError("frozen input changed")
    _, loaded = _load_stage2_state(settings)
    artifacts = loaded[DOCUMENT_ID]
    if {str(row["context_pack_id"]) for row in packs} != EXPECTED_CONTEXTS:
        raise PAT90Stage3AClosureError("context pack set changed")
    loaded_packs = sorted(
        artifacts["candidate_context_packs"], key=lambda row: str(row["context_pack_id"])
    )
    if loaded_packs != packs:
        raise PAT90Stage3AClosureError("Stage2 context-pack bytes changed")
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise PAT90Stage3AClosureError("active run.lock exists")
    return artifacts, packs


def _build_dispositions(packs: list[dict[str, Any]]) -> dict[str, Any]:
    evidence_to_packs: dict[str, set[str]] = {}
    units: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    pack_coverage: list[dict[str, Any]] = []
    for pack in sorted(packs, key=lambda row: str(row["context_pack_id"])):
        pack_id = str(pack["context_pack_id"])
        evidence_ids = sorted(str(value) for value in pack.get("evidence_ids") or [])
        for evidence_id in evidence_ids:
            evidence_to_packs.setdefault(evidence_id, set()).add(pack_id)
        unit_id = "PYCOMP-" + hashlib.sha256(
            f"{DOCUMENT_ID}|{pack_id}|unresolved_for_review".encode()
        ).hexdigest()[:20].upper()
        units.append(
            {
                "execution_id": unit_id,
                "document_id": DOCUMENT_ID,
                "context_pack_id": pack_id,
                "terminal_status": "python_covered",
                "disposition": "unresolved_for_review",
                "candidate_count": 0,
                "evidence_count": len(evidence_ids),
                "provider_ready": False,
                "dependency_sha256": canonical_request_payload_hash(
                    {
                        "context_pack_id": pack_id,
                        "evidence_ids": evidence_ids,
                        "prior_adjudication": "unresolved_for_review",
                    }
                ),
            }
        )
        issue = ExtractionIssue(
            issue_id="ISSUE-" + hashlib.sha256(
                f"{DOCUMENT_ID}|{pack_id}|zero-candidate-unresolved".encode()
            ).hexdigest()[:20].upper(),
            document_id=DOCUMENT_ID,
            issue_code=IssueCode.COVERAGE_GAP,
            severity="warning",
            message=(
                "Stage2 context remains unresolved_for_review after the frozen "
                "ambiguity adjudication; no extraction candidate was fabricated."
            ),
            context_pack_id=pack_id,
            evidence_ids=evidence_ids,
            details={
                "terminal_disposition": "unresolved_for_review",
                "candidate_materialization_allowed": False,
                "provider_calls_added": 0,
            },
        )
        issues.append(issue.model_dump(mode="json"))
        pack_coverage.append(
            PackCoverage(
                context_pack_id=pack_id,
                extractor_kind=Stage3AExtractorKind.COMPLETENESS_AUDIT,
                processed=True,
                candidate_count=0,
                notes="unresolved_for_review",
            ).model_dump(mode="json")
        )
    evidence = [
        {
            "document_id": DOCUMENT_ID,
            "evidence_id": evidence_id,
            "disposition": "unresolved_for_review",
            "candidate_ids": [],
            "context_pack_ids": sorted(pack_ids),
            "rule": "zero-candidate-explicit-evidence-disposition-v1",
            "candidate_materialization_allowed": False,
        }
        for evidence_id, pack_ids in sorted(evidence_to_packs.items())
    ]
    if len(evidence) != 152:
        raise PAT90Stage3AClosureError(f"evidence count changed: {len(evidence)}")
    return {
        "units": units,
        "issues": issues,
        "evidence": evidence,
        "pack_coverage": pack_coverage,
    }


def _active_path(settings: Settings) -> Path:
    return (
        settings.literature_v2_stage3a_root
        / "real"
        / DOCUMENT_ID
        / "revisions"
        / REVISION
        / "active_artifacts"
    )


def _write_active(
    settings: Settings,
    *,
    artifacts: dict[str, Any],
    dispositions: dict[str, Any],
    closure_plan_sha256: str,
) -> tuple[Path, dict[str, Any]]:
    active = _active_path(settings)
    active.mkdir(parents=True, exist_ok=True)
    metadata = _metadata(DOCUMENT_ID, artifacts)
    usage = Stage3AUsageReport(
        **metadata,
        provider_calls=0,
        real_provider_calls=0,
        cache_hits=0,
        input_tokens=0,
        output_tokens=0,
        failures=0,
        routes=[],
        maximum_full_request_tokens=0,
        soft_limit_exceeded_count=0,
        mock_calls=0,
        fallback_calls=0,
    )
    coverage = ExtractionCoverageReport(
        document_id=DOCUMENT_ID,
        primary_pack_count=4,
        processed_primary_pack_count=4,
        data_table_count=0,
        table_row_coverage=[],
        pack_coverage=[
            PackCoverage.model_validate(row) for row in dispositions["pack_coverage"]
        ],
        completeness_audit_ran=True,
        completeness_repair_count=0,
        missed_evidence_ids=[],
    )
    report = Stage3AReport(
        **metadata,
        status="extracted",
        candidate_counts={},
        validated_count=0,
        unmapped_count=0,
        dropped_count=0,
        quarantined_count=0,
        conflict_count=0,
        unresolved_count=0,
        duplicate_count=0,
        disposition_counts={},
        checkpoint_hits=0,
        completeness_repair_count=0,
        warnings=[
            "all four Stage2 context packs remain unresolved_for_review",
            "zero candidates were materialized; downstream Stage3B is not activated",
        ],
        errors=[],
    )
    _write_jsonl_once(active / "extraction_candidates.jsonl", [])
    _write_jsonl_once(active / "extraction_issues.jsonl", dispositions["issues"])
    _write_jsonl_once(active / "evidence_dispositions.jsonl", dispositions["evidence"])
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
            "stage2_artifact_set": canonical_request_payload_hash(artifacts),
            "zero_call_plan": PLAN_SHA256["patent_stage3a_execution_proposal.json"],
            "closure_plan": closure_plan_sha256,
        },
        "artifacts": {
            name: {"path": name, "sha256": _sha(active / name)} for name in core
        },
    }
    _write_once(active / "artifact_manifest.json", manifest)
    checkpoint = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "complete",
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "candidate_snapshot_sha256": canonical_request_payload_hash([]),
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
        raise PAT90Stage3AClosureError(
            f"Stage3A validator failed: {validation['issues']}"
        )
    pointer = {
        "document_id": DOCUMENT_ID,
        "active_revision": REVISION,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "stage3a_report_sha256": _sha(active / "stage3a_report.json"),
        "stage3a_checkpoint_sha256": _sha(active / "stage3a_checkpoint.json"),
    }
    _write_once(active.parents[2] / "stage3a_active_revision.json", pointer)
    return active, validation


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    artifacts, packs = _gate(settings)
    output = settings.project_root / OUTPUT_REL
    output.mkdir(parents=True, exist_ok=True)
    runs = [_build_dispositions(packs) for _ in range(3)]
    run_hashes = [canonical_request_payload_hash(row) for row in runs]
    if len(set(run_hashes)) != 1:
        raise PAT90Stage3AClosureError("three-run closure is unstable")
    dispositions = runs[0]
    closure_plan = {
        "version": VERSION,
        "status": "python_only_complete",
        "document_id": DOCUMENT_ID,
        "context_pack_count": 4,
        "python_covered_units": 4,
        "provider_ready_units": 0,
        "candidate_count": 0,
        "issue_count": 4,
        "evidence_disposition_count": 152,
        "missed_evidence_ids": [],
        "provider_request_set_sha256": canonical_request_payload_hash([]),
        "provider_calls_authorized": 0,
        "stage3b_activation_allowed": False,
    }
    if resume_only:
        before = _tree_hash(output)
        validation = validate_stage3a_artifact_set(_active_path(settings))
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
    input_snapshot = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "plan_artifacts": PLAN_SHA256,
        "stage2_artifact_set_sha256": canonical_request_payload_hash(artifacts),
        "ledger": BASELINE,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
    }
    _write_once(output / "input_snapshot.json", input_snapshot)
    _write_jsonl_once(output / "completeness_units.jsonl", dispositions["units"])
    _write_jsonl_once(output / "evidence_dispositions.jsonl", dispositions["evidence"])
    closure_plan_sha256 = _write_once(output / "closure_plan.json", closure_plan)
    _write_once(
        output / "budget_proposal.json",
        {
            "version": VERSION,
            "status": "no_provider_budget_required",
            "baseline": BASELINE,
            "provider_units": 0,
            "serialized_input_tokens": 0,
            "configured_output_tokens": 0,
            "suggested_cumulative_hard_cap": BASELINE,
        },
    )
    stability = {
        "version": VERSION,
        "stable": True,
        "run_sha256": run_hashes,
        "provider_calls": 0,
        "ledger_unchanged": True,
        "candidate_set_sha256": canonical_request_payload_hash([]),
    }
    _write_once(output / "stability_proof.json", stability)
    active, validation = _write_active(
        settings,
        artifacts=artifacts,
        dispositions=dispositions,
        closure_plan_sha256=closure_plan_sha256,
    )
    result = {
        "version": VERSION,
        "status": "stage3a_complete_zero_candidate",
        "document_id": DOCUMENT_ID,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "ledger": BASELINE,
        "context_pack_count": 4,
        "candidate_count": 0,
        "issue_count": 4,
        "evidence_disposition_count": 152,
        "missed_evidence_count": 0,
        "formal_package_created": False,
        "stage3b_activated": False,
        "active_artifacts": str(active.relative_to(settings.project_root)),
        "active_validation": validation,
    }
    _write_once(output / "closure_report.json", result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
