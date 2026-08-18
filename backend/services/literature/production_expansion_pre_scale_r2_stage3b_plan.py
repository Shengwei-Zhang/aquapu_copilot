"""Freeze a zero-provider Stage 3B plan for the pre-scale R2 documents.

This adapter deliberately consumes the six active, root-level Stage 3A artifact
sets produced by ``production-expansion-pre-scale-r2``.  It reuses the shared
Stage 3B relation planner, while replacing the older Canary input and handoff
readers so no stale Pilot/Canary revision can enter the request graph.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature import canary_stage3b_zero_call_planner as planner
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.production_expansion_pre_scale_r2_shared_runner import (
    DOCUMENTS as JOB_DOCUMENTS,
)
from backend.services.literature.production_jobs import LiteratureProductionJobService
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import (
    _load_stage2_artifacts,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_validation import stable_id

VERSION = "production-expansion-pre-scale-r2-stage3b-zero-call-plan-r1"
OUTPUT_REL = (
    "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
    "stage3b-zero-call-plan-r1"
)
STAGE3A_EXECUTION_REL = (
    "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
    "stage3a-completeness-execution-r1"
)
DOCUMENT_ORDER = tuple(row[0] for row in JOB_DOCUMENTS)
BASELINE_LEDGER = {
    "billable_calls": 128,
    "input_tokens": 926_855,
    "output_tokens": 209_747,
    "semantic_calls": 128,
    "transport_retry_attempts": 0,
}
EXECUTION_BINDINGS = {
    "preflight.json": "e5814df560a76511eb64b34b68a341560e5137e2b2ff24450385099affe28741",
    "execution_checkpoint.json": (
        "2596d3a6be6a1841aceb6d83f104693a12ceeb56d503c330d9bf0dcbc9def61d"
    ),
    "execution_report.json": (
        "61b3895ef49ca44fbac8c28a794349e74c36f485f907c62c9041967d9475802c"
    ),
    "resume_proof.json": (
        "90783e4941278e6c6eacbfb2ad3990701654c7aa4f756d59b42067e42ce4ccf9"
    ),
}
EXPECTED_TYPES = {
    "sample_mention": 11,
    "formulation_fact": 107,
    "procedure_step": 76,
    "test_method": 18,
    "measurement": 26,
}
EXPECTED_STATUS = {
    "validated": 124,
    "unmapped": 8,
    "quarantined": 47,
    "dropped": 59,
}
EXPECTED_DOCS = {
    "LIT-04E2B784D659": {"candidates": 2, "measurements": 0},
    "LIT-7D3FC1E75EF3": {"candidates": 46, "measurements": 4},
    "LIT-F66C749FA762": {"candidates": 18, "measurements": 6},
    "LIT-F93F05AF99DF": {"candidates": 24, "measurements": 16},
    "PAT-C3B70D9CF037": {"candidates": 80, "measurements": 0},
    "PAT-E09C7B2A7867": {"candidates": 68, "measurements": 0},
}


class PreScaleStage3BPlanningError(RuntimeError):
    """A frozen input, identity, dependency, or zero-call gate failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise PreScaleStage3BPlanningError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stage3a_dir(settings: Settings, document_id: str) -> Path:
    return settings.literature_v2_stage3a_root / "real" / document_id


def _freeze_stage2(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_literature_v2_config(settings.literature_v2_config)
    validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not validation.valid:
        raise PreScaleStage3BPlanningError("corpus manifest is invalid")
    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    artifact_names = (
        "document_profile.json",
        "section_map.jsonl",
        "chunks.jsonl",
        "chunk_classification.jsonl",
        "candidate_context_packs.jsonl",
        "table_semantics.jsonl",
        "usage_report.json",
        "stage2_report.json",
        "stage2_checkpoint.json",
    )
    for document_id in DOCUMENT_ORDER:
        root = settings.literature_v2_stage2_root / "real" / document_id
        if not validate_stage2_artifact_set(root).get("valid"):
            raise PreScaleStage3BPlanningError(f"Stage 2 invalid: {document_id}")
        if (root / "run.lock").exists():
            raise PreScaleStage3BPlanningError(f"Stage 2 run.lock: {document_id}")
        artifacts = _load_stage2_artifacts(root)
        frozen[document_id] = {
            "document_id": document_id,
            "source_sha256": artifacts["document_profile"]["source_hash"],
            "artifact_sha256": {
                name: _sha(root / name)
                for name in artifact_names
                if (root / name).is_file()
            },
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "chunk_count": len(artifacts["chunks"]),
            "table_count": len(artifacts.get("table_semantics") or []),
        }
        loaded[document_id] = artifacts
    return frozen, loaded


def _freeze_inputs(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    execution_root = settings.project_root / STAGE3A_EXECUTION_REL
    for name, expected_binding in EXECUTION_BINDINGS.items():
        if _sha(execution_root / name) != expected_binding:
            raise PreScaleStage3BPlanningError(f"frozen Stage 3A input changed: {name}")
    execution_report = _json(execution_root / "execution_report.json")
    if execution_report.get("aggregate_usage") != BASELINE_LEDGER:
        raise PreScaleStage3BPlanningError("Stage 3A ledger baseline changed")
    if execution_report.get("status") != "stage3a_valid":
        raise PreScaleStage3BPlanningError("Stage 3A execution is not valid")
    resume = _json(execution_root / "resume_proof.json")
    if not (
        resume.get("resumed") is True
        and resume.get("provider_calls_added") == 0
        and resume.get("ledger_unchanged") is True
        and resume.get("stage3a_sha_unchanged") is True
    ):
        raise PreScaleStage3BPlanningError("Stage 3A resume proof changed")

    jobs = LiteratureProductionJobService(settings)
    aggregate = Counter[str]()
    job_inputs: dict[str, Any] = {}
    for document_id, job_id, profile in JOB_DOCUMENTS:
        record = jobs.store.read(job_id)
        if record.document_id != document_id or record.routing_profile != profile:
            raise PreScaleStage3BPlanningError(f"job identity changed: {document_id}")
        for key in BASELINE_LEDGER:
            aggregate[key] += int(record.usage.get(key, 0))
        job_root = settings.literature_job_root / job_id
        job_inputs[document_id] = {
            "job_id": job_id,
            "job_record_sha256": _sha(job_root / "job.json"),
            "routing_log_sha256": _sha(job_root / "routing_usage.csv"),
            "cache_tree_sha256": planner._tree_sha(job_root / "cache"),
            "raw_response_tree_sha256": planner._tree_sha(
                job_root / "raw_provider_responses"
            ),
        }
    if dict(aggregate) != BASELINE_LEDGER:
        raise PreScaleStage3BPlanningError("per-document ledgers changed")

    stage2_frozen, stage2_loaded = _freeze_stage2(settings)
    all_candidates: list[dict[str, Any]] = []
    document_inputs: dict[str, Any] = {}
    completeness_statuses: Counter[str] = Counter()
    coverage_gap_count = 0
    stage3a_artifact_names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_coverage.json",
        "stage3a_report.json",
        "stage3a_checkpoint.json",
        "stage3a_completeness_audit_progress.json",
        "stage3a_completeness_audit_v3_results.json",
        "usage_report.json",
    )
    for document_id in DOCUMENT_ORDER:
        root = _stage3a_dir(settings, document_id)
        validation = validate_stage3a_artifact_set(root)
        if not validation.get("valid"):
            raise PreScaleStage3BPlanningError(f"Stage 3A invalid: {document_id}")
        if (root / "run.lock").exists():
            raise PreScaleStage3BPlanningError(f"Stage 3A run.lock: {document_id}")
        candidates = _jsonl(root / "extraction_candidates.jsonl")
        issues = _jsonl(root / "extraction_issues.jsonl")
        coverage = _json(root / "extraction_coverage.json")
        report = _json(root / "stage3a_report.json")
        progress = _json(root / "stage3a_completeness_audit_progress.json")
        expected = EXPECTED_DOCS[document_id]
        if len(candidates) != expected["candidates"]:
            raise PreScaleStage3BPlanningError(
                f"candidate count changed: {document_id}"
            )
        measurement_count = sum(
            str(row.get("candidate_type")) == "measurement" for row in candidates
        )
        if measurement_count != expected["measurements"]:
            raise PreScaleStage3BPlanningError(
                f"measurement count changed: {document_id}"
            )
        if coverage.get("missed_evidence_ids") != []:
            raise PreScaleStage3BPlanningError(f"missed evidence: {document_id}")
        if sum(bool(row.get("stage2_context_unresolved")) for row in candidates):
            raise PreScaleStage3BPlanningError(
                f"Stage 2 unresolved candidate changed: {document_id}"
            )
        candidate_ids = [str(row["candidate_id"]) for row in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise PreScaleStage3BPlanningError(
                f"duplicate candidate ID: {document_id}"
            )
        completed = cast(dict[str, dict[str, Any]], progress.get("completed_units") or {})
        if progress.get("completed_unit_count") != progress.get("planned_units"):
            raise PreScaleStage3BPlanningError(
                f"completeness unit not terminal: {document_id}"
            )
        completeness_statuses.update(
            str(value.get("status")) for value in completed.values()
        )
        all_candidates.extend(candidates)
        coverage_gap_count += sum(
            row.get("issue_code") == "coverage_gap" for row in issues
        )
        document_inputs[document_id] = {
            "source_sha256": report.get("source_hash"),
            "stage2_active_artifacts": stage2_frozen[document_id],
            "stage3a_artifact_sha256": {
                name: _sha(root / name)
                for name in stage3a_artifact_names
                if (root / name).is_file()
            },
            "candidate_count": len(candidates),
            "issue_count": len(issues),
            "stage2_context_unresolved_candidates": 0,
            "orphan_measurement_candidates": measurement_count,
            "completeness_unit_count": progress.get("planned_units"),
            "schema_version": report.get("schema_version"),
            "field_dictionary_version": report.get("field_dictionary_version"),
            "locator_version": report.get("locator_version"),
            "job_lineage": job_inputs[document_id],
        }

    if len(all_candidates) != 238:
        raise PreScaleStage3BPlanningError("aggregate candidate count changed")
    if Counter(str(row["candidate_type"]) for row in all_candidates) != Counter(
        EXPECTED_TYPES
    ):
        raise PreScaleStage3BPlanningError("candidate type counts changed")
    if Counter(str(row["validation_status"]) for row in all_candidates) != Counter(
        EXPECTED_STATUS
    ):
        raise PreScaleStage3BPlanningError("candidate status counts changed")
    payloads: dict[str, str] = {}
    for row in all_candidates:
        candidate_id = str(row["candidate_id"])
        digest = planner._payload_sha(row)
        if candidate_id in payloads and payloads[candidate_id] != digest:
            raise PreScaleStage3BPlanningError("same ID has different payload")
        payloads[candidate_id] = digest
    if len(payloads) != len(all_candidates):
        raise PreScaleStage3BPlanningError("candidate IDs are not globally unique")
    if completeness_statuses != Counter(
        {"python_covered": 43, "provider_completed": 20}
    ):
        raise PreScaleStage3BPlanningError("completeness terminal counts changed")

    frozen = {
        "version": f"{VERSION}-input-snapshot-v1",
        "status": "frozen_zero_call",
        "stage3a_execution_artifact_sha256": EXECUTION_BINDINGS,
        "stage3a_ledger": BASELINE_LEDGER,
        "documents": document_inputs,
        "aggregate": {
            "candidate_count": 238,
            "candidate_type_counts": EXPECTED_TYPES,
            "validation_status_counts": EXPECTED_STATUS,
            "stage2_context_unresolved_candidates": 0,
            "orphan_measurement_candidates": 26,
            "candidate_id_unique": True,
            "same_id_different_payload": 0,
            "completeness_units": 63,
            "python_covered_units": 43,
            "provider_completed_units": 20,
            "explicit_unresolved_units": 0,
            "missed_evidence": 0,
            "coverage_gaps_carried_review_only": coverage_gap_count,
        },
        "reasoning_content_used": False,
        "stage2_frozen_sha256": planner._payload_sha(stage2_frozen),
        "job_lineage_sha256": planner._payload_sha(job_inputs),
    }
    return frozen, {"candidates": all_candidates, "stage2": stage2_loaded}


def _unresolved_handoff(
    candidates: list[dict[str, Any]],
    dispositions: list[dict[str, Any]],
    formulation_rows: list[dict[str, Any]],
    procedure_rows: list[dict[str, Any]],
    measurement_rows: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    del candidates
    rows: list[dict[str, Any]] = []
    for row in dispositions:
        if row["disposition"] in {
            "quarantined_stage2_context_unresolved",
            "unresolved_unmapped_field",
            "excluded_claim_secondary",
            "unresolved_table_cell",
        }:
            rows.append(
                {
                    "handoff_id": stable_id(
                        "HND",
                        str(row["document_id"]),
                        str(row["candidate_id"]),
                        str(row["disposition"]),
                    ),
                    "document_id": row["document_id"],
                    "candidate_id": row["candidate_id"],
                    "issue_id": None,
                    "scope": "candidate",
                    "terminal_status": (
                        "unresolved_for_review"
                        if "unresolved" in row["disposition"]
                        else "quarantined_dependency"
                    ),
                    "reason": row["disposition"],
                    "provider_retry_allowed": False,
                    "reasoning_content_used": False,
                }
            )
    for matrix_row in formulation_rows + procedure_rows + measurement_rows:
        if matrix_row["disposition"] in {
            "dependency_dropped",
            "stage2_context_unresolved",
            "unresolved_table_cell",
            "excluded_claim_secondary",
            "unmapped_field",
        }:
            candidate_id = str(matrix_row["candidate_id"])
            if not any(existing.get("candidate_id") == candidate_id for existing in rows):
                rows.append(
                    {
                        "handoff_id": stable_id(
                            "HND",
                            str(matrix_row["document_id"]),
                            candidate_id,
                            str(matrix_row["disposition"]),
                        ),
                        "document_id": matrix_row["document_id"],
                        "candidate_id": candidate_id,
                        "issue_id": None,
                        "scope": "candidate_dependency",
                        "terminal_status": "quarantined_dependency",
                        "reason": matrix_row["disposition"],
                        "provider_retry_allowed": False,
                        "reasoning_content_used": False,
                    }
                )
    for document_id in DOCUMENT_ORDER:
        root = _stage3a_dir(settings, document_id)
        for issue in _jsonl(root / "extraction_issues.jsonl"):
            if issue.get("issue_code") == "coverage_gap" and issue.get("candidate_id") is None:
                rows.append(
                    {
                        "handoff_id": stable_id(
                            "HND", document_id, str(issue["issue_id"])
                        ),
                        "document_id": document_id,
                        "candidate_id": None,
                        "issue_id": issue["issue_id"],
                        "scope": "evidence_coverage",
                        "terminal_status": "unresolved_for_review",
                        "reason": "stage3a_coverage_gap_review_only",
                        "context_pack_id": issue.get("context_pack_id"),
                        "table_id": (issue.get("details") or {}).get("table_id"),
                        "evidence_ids": issue.get("evidence_ids") or [],
                        "provider_retry_allowed": False,
                        "reasoning_content_used": False,
                    }
                )
    rows.sort(key=lambda row: (str(row.get("document_id")), str(row["handoff_id"])))
    return rows


def _configure() -> None:
    planner.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REL": OUTPUT_REL,
            "BASELINE_LEDGER": {
                key: BASELINE_LEDGER[key]
                for key in ("billable_calls", "input_tokens", "output_tokens")
            },
            "EXPECTED_TYPES": EXPECTED_TYPES,
            "EXPECTED_STATUS": EXPECTED_STATUS,
            "EXPECTED_DOCS": EXPECTED_DOCS,
            "DOCUMENT_ORDER": DOCUMENT_ORDER,
            "_stage3a_dir": _stage3a_dir,
            "_freeze_inputs": _freeze_inputs,
            "_unresolved_handoff": _unresolved_handoff,
        }
    )


def _protected_snapshot(settings: Settings) -> dict[str, Any]:
    execution_root = settings.project_root / STAGE3A_EXECUTION_REL
    return {
        "stage3a_execution_tree_sha256": planner._tree_sha(execution_root),
        "stage2": {
            document_id: planner._tree_sha(
                settings.literature_v2_stage2_root / "real" / document_id
            )
            for document_id in DOCUMENT_ORDER
        },
        "stage3a": {
            document_id: planner._tree_sha(_stage3a_dir(settings, document_id))
            for document_id in DOCUMENT_ORDER
        },
        "jobs": {
            document_id: {
                "job": _sha(settings.literature_job_root / job_id / "job.json"),
                "routing": _sha(
                    settings.literature_job_root / job_id / "routing_usage.csv"
                ),
            }
            for document_id, job_id, _ in JOB_DOCUMENTS
        },
    }


def plan(settings: Settings | None = None) -> dict[str, Any]:
    settings = settings or Settings()
    _configure()
    output_root = settings.project_root / OUTPUT_REL
    lock_paths = [
        _stage3a_dir(settings, document_id) / "run.lock"
        for document_id in DOCUMENT_ORDER
    ] + [output_root / "run.lock"]
    if any(path.exists() for path in lock_paths):
        raise PreScaleStage3BPlanningError("active run.lock exists")
    protected_before = _protected_snapshot(settings)
    runs = [planner._build(settings) for _ in range(3)]
    run_hashes = [
        {name: hashlib.sha256(content).hexdigest() for name, content in run.items()}
        for run in runs
    ]
    if not (run_hashes[0] == run_hashes[1] == run_hashes[2]):
        raise PreScaleStage3BPlanningError("three replans are not byte-stable")
    with RunLock(output_root / "run.lock", VERSION):
        for name, content in runs[0].items():
            planner._write_once(output_root / name, content)
    protected_after = _protected_snapshot(settings)
    if protected_after != protected_before:
        raise PreScaleStage3BPlanningError("zero-call plan modified upstream state")

    feasibility = _json(output_root / "stage3b_output_feasibility.json")
    contracts = cast(list[dict[str, Any]], feasibility["contracts"])
    request_set_sha = canonical_request_payload_hash(
        [row["canonical_request_sha256"] for row in contracts]
    )
    execution_unit_set_sha = canonical_request_payload_hash(
        [row["pack_id"] for row in contracts]
    )
    relation_packs_sha = _sha(output_root / "stage3b_relation_packs.jsonl")
    request_manifest = {
        "version": f"{VERSION}-executor-request-set-v1",
        "status": "awaiting_explicit_request_set_approval",
        "relation_packs_sha256": relation_packs_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "request_count": len(contracts),
        "request_sha256": [row["canonical_request_sha256"] for row in contracts],
        "cache_keys_unique": len({row["cache_key"] for row in contracts})
        == len(contracts),
        "provider_calls_added": 0,
    }
    request_manifest_sha = planner._write_once(
        output_root / "stage3b_executor_request_set_manifest.json",
        planner._canonical_bytes(request_manifest),
    )
    stability = {
        "version": f"{VERSION}-stability-proof-v1",
        "runs": [
            {"run": index, "artifact_hashes": run_hashes[index - 1], "provider_calls": 0}
            for index in range(1, 4)
        ],
        "input_snapshot_equal": len(
            {row["stage3b_input_snapshot_manifest.json"] for row in run_hashes}
        )
        == 1,
        "relation_pack_set_equal": len(
            {row["stage3b_relation_packs.jsonl"] for row in run_hashes}
        )
        == 1,
        "request_cache_identity_equal": len(
            {row["stage3b_output_feasibility.json"] for row in run_hashes}
        )
        == 1,
        "budget_equal": len(
            {row["stage3b_budget_proposal.json"] for row in run_hashes}
        )
        == 1,
        "upstream_unchanged": protected_before == protected_after,
        "protected_sha256": planner._payload_sha(protected_after),
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "write_once_noop_runs": [2, 3],
    }
    stability_sha = planner._write_once(
        output_root / "stage3b_stability_proof.json",
        planner._canonical_bytes(stability),
    )
    report = _json(output_root / "stage3b_zero_call_plan_report.json")
    final_report = {
        "version": f"{VERSION}-report-v1",
        "status": report["status"],
        "input_snapshot_sha256": report["input_snapshot_sha256"],
        "relation_packs_sha256": relation_packs_sha,
        "dependency_graph_sha256": _sha(output_root / "stage3b_dependency_graph.json"),
        "feasibility_sha256": _sha(output_root / "stage3b_output_feasibility.json"),
        "budget_proposal_sha256": _sha(output_root / "stage3b_budget_proposal.json"),
        "stability_proof_sha256": stability_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": execution_unit_set_sha,
        "request_set_manifest_sha256": request_manifest_sha,
        "provider_relation_packs": report["provider_relation_packs"],
        "pack_kind_counts": report["pack_kind_counts"],
        "route_distribution": report["route_distribution"],
        "deterministic": report["deterministic"],
        "estimated_human_review_rows": report["estimated_human_review_rows"],
        "budget": report["budget"],
        "provider_calls_added": 0,
        "stage3b_execution_started": False,
    }
    report_sha = planner._write_once(
        output_root / "stage3b_plan_report.json",
        planner._canonical_bytes(final_report),
    )
    return {**final_report, "plan_report_sha256": report_sha}


def main() -> int:
    print(json.dumps(plan(), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
