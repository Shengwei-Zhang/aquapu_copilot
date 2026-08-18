"""Create a deterministic zero-relation Stage 3B package for PAT-90CA31F13A9A."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_stage3b import (
    ResolutionIssue,
    Stage3BIssueCode,
    Stage3BReport,
    Stage3BUsageReport,
)
from backend.domain.unified_extraction_schemas import (
    Document,
    DocumentPackage,
    canonical_document_package_payload,
)
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.production_batch1_wave1_stage3a_extraction_r1 import (
    _load_stage2_state,
)
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set
from backend.services.literature.stage3b_pipeline import validate_stage3b_artifact_set
from backend.services.literature.stage3b_validation import stable_id

DOCUMENT_ID = "PAT-90CA31F13A9A"
STAGE3A_REVISION = "production-batch1-wave1-pat90-stage3a-zero-candidate-closure-r1"
VERSION = "production-batch1-wave1-pat90-stage3b-zero-relation-r1"
REVISION = VERSION
BASELINE = {"billable_calls": 291, "input_tokens": 3_081_834, "output_tokens": 576_312}
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production-batch1-wave1-pat90-stage3b-zero-relation-r1"
)


class PAT90Stage3BError(RuntimeError):
    """The zero-relation Stage 3B graph cannot be closed safely."""


def _bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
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
        raise PAT90Stage3BError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_bytes(row) for row in rows)
    if path.exists() and path.read_bytes() != content:
        raise PAT90Stage3BError(f"write-once artifact changed: {path}")
    if not path.exists():
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PAT90Stage3BError(f"expected object: {path}")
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
            {"path": path.relative_to(root).as_posix(), "sha256": _sha(path)}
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
    return stage3a, active, settings.project_root / OUTPUT_REL


def _document(artifacts: dict[str, Any]) -> Document:
    profile = artifacts["document_profile"]
    return Document(
        document_id=DOCUMENT_ID,
        filename="CN202610329186_FullTextImage.pdf",
        source_path="data/real_data/patents/CN202610329186_FullTextImage.pdf",
        sha256=str(profile["source_hash"]),
        language=str(profile["primary_language"]["value"]),
        document_type=str(profile["document_type"]["value"]),
        title=str(profile["title"]["value"]),
        page_count=11,
    )


def _build_issues(completeness_units: list[dict[str, Any]]) -> list[ResolutionIssue]:
    return [
        ResolutionIssue(
            issue_id=stable_id(
                "ISS", DOCUMENT_ID, str(row["context_pack_id"]), "unresolved-context"
            ),
            document_id=DOCUMENT_ID,
            issue_code=Stage3BIssueCode.CROSS_PACK_AMBIGUOUS,
            severity="info",
            message=(
                "Stage2 context remains unresolved_for_review and generated no "
                "candidate or formal relation."
            ),
            evidence_ids=[],
            details={
                "context_pack_id": row["context_pack_id"],
                "stage3a_disposition": row["disposition"],
            },
        )
        for row in sorted(completeness_units, key=lambda item: str(item["context_pack_id"]))
    ]


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    stage3a, active, output = _paths(settings)
    validation3a = validate_stage3a_artifact_set(stage3a)
    if not validation3a["valid"]:
        raise PAT90Stage3BError("active Stage3A is invalid")
    if _jsonl(stage3a / "extraction_candidates.jsonl"):
        raise PAT90Stage3BError("zero-candidate Stage3A unexpectedly contains candidates")
    stage3a_pointer = _json(stage3a.parents[2] / "stage3a_active_revision.json")
    if stage3a_pointer.get("active_revision") != STAGE3A_REVISION:
        raise PAT90Stage3BError("Stage3A active revision changed")
    closure_root = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/"
        "production-batch1-wave1-pat90-stage3a-zero-candidate-closure-r1"
    )
    closure = _json(closure_root / "closure_report.json")
    if closure.get("candidate_count") != 0 or closure.get("ledger") != BASELINE:
        raise PAT90Stage3BError("Stage3A closure state changed")
    completeness_units = _jsonl(closure_root / "completeness_units.jsonl")
    if len(completeness_units) != 4 or any(
        row.get("disposition") != "unresolved_for_review" for row in completeness_units
    ):
        raise PAT90Stage3BError("Stage3A unresolved context set changed")
    _, loaded = _load_stage2_state(settings)
    artifacts = loaded[DOCUMENT_ID]
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise PAT90Stage3BError("active run.lock exists")
    issues_runs = [_build_issues(completeness_units) for _ in range(3)]
    run_hashes = [
        canonical_request_payload_hash(
            [item.model_dump(mode="json") for item in issue_rows]
        )
        for issue_rows in issues_runs
    ]
    if len(set(run_hashes)) != 1:
        raise PAT90Stage3BError("three deterministic reconciliations are unstable")
    issues = issues_runs[0]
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
    output.mkdir(parents=True, exist_ok=True)
    input_snapshot = {
        "version": VERSION,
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
    _write_once(
        output / "deterministic_plan.json",
        {
            "version": VERSION,
            "status": "deterministic_execution_complete",
            "candidate_count": 0,
            "canonical_samples": 0,
            "canonical_test_methods": 0,
            "provider_relation_packs": 0,
            "provider_request_set_sha256": canonical_request_payload_hash([]),
            "same_wave_dependency": 0,
            "provider_calls_authorized": 0,
            "unresolved_context_packs": 4,
        },
    )
    _write_once(
        output / "stability_proof.json",
        {
            "version": VERSION,
            "stable": True,
            "run_sha256": run_hashes,
            "provider_calls": 0,
            "ledger_unchanged": True,
        },
    )
    active.mkdir(parents=True, exist_ok=True)
    package = DocumentPackage(
        package_id=stable_id("PKG", DOCUMENT_ID),
        root_dir=Path("."),
        document=_document(artifacts),
    )
    _write_jsonl_once(active / "sample_registry.jsonl", [])
    _write_jsonl_once(active / "sample_relations.jsonl", [])
    _write_jsonl_once(active / "experiment_series.jsonl", [])
    _write_jsonl_once(active / "candidate_resolution.jsonl", [])
    _write_jsonl_once(
        active / "resolution_issues.jsonl",
        [row.model_dump(mode="json") for row in issues],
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
        "prompt_versions": {"relation_pack": "not_run_zero_candidate"},
        "routing_policy_version": stage3a_report["routing_policy_version"],
        "provider_provenance": "local_deterministic",
        "provider_runs": [],
        "patent_inheritance_status": "unresolved_no_candidate",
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
    report = Stage3BReport(
        **metadata,
        status="resolved",
        sample_count_before_merge=0,
        sample_count_after_merge=0,
        experiment_series_count=0,
        relation_counts={},
        formal_counts={
            "samples": 0,
            "formulation_facts": 0,
            "procedure_steps": 0,
            "test_methods": 0,
            "measurements": 0,
            "aggregate_statistics": 0,
        },
        unresolved_count=4,
        quarantined_count=0,
        conflict_count=0,
        orphan_measurement_count=0,
        patent_relation_path_validated=False,
        warnings=[
            "All four review-only contexts remain unresolved_for_review.",
            "No candidate existed, so no relation or formal entity was materialized.",
        ],
        errors=[],
    )
    _write_once(active / "usage_report.json", usage.model_dump(mode="json"))
    _write_once(active / "stage3b_report.json", report.model_dump(mode="json"))
    _write_once(
        active / "stage3b_checkpoint.json",
        {
            "version": VERSION,
            "document_id": DOCUMENT_ID,
            "status": "complete",
            "provider_request_set_sha256": canonical_request_payload_hash([]),
            "terminal_python_units": 4,
            "cumulative_ledger": BASELINE,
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
            "document_id": DOCUMENT_ID,
            "revision": REVISION,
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
    if not validation["valid"]:
        raise PAT90Stage3BError(f"Stage3B validator failed: {validation['issues']}")
    _write_once(
        active.parents[2] / "stage3b_active_revision.json",
        {
            "document_id": DOCUMENT_ID,
            "active_revision": REVISION,
            "active_artifacts": str(active.relative_to(settings.project_root)),
            "stage3b_report_sha256": _sha(active / "stage3b_report.json"),
            "stage3b_checkpoint_sha256": _sha(active / "stage3b_checkpoint.json"),
        },
    )
    result = {
        "version": VERSION,
        "status": "stage3b_complete_zero_relation",
        "document_id": DOCUMENT_ID,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "ledger": BASELINE,
        "formal_counts": report.formal_counts,
        "formal_measurement_orphan": 0,
        "unresolved_context_packs": 4,
        "dropped_candidates_revived": 0,
        "validator": validation,
        "next_stage_provider_calls_authorized": 0,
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
