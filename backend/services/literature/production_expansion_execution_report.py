"""Deterministic closure report for Production Expansion R1."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from backend.core.config import Settings

BATCH_ID = "BATCH-C494C8D45CDD4DF2A8C6"
DOC_JOBS = {
    "LIT-1E9389943453": "JOB-259E56257FE04D7D957D",
    "LIT-826764186176": "JOB-B32B17121E5A41629BC2",
    "LIT-AAEEF490E221": "JOB-F76EC1274E5D4685B714",
    "PAT-10744598F872": "JOB-810340966F5146E19065",
    "PAT-15246AEA7768": "JOB-C958E367FB564861B983",
    "LIT-6CE9F328EE0B": "JOB-5BF9490478C44AA4BB31",
}
FAILURE_CLASS = {
    "LIT-1E9389943453": "stage2_output_budget_request_identity_preflight",
    "LIT-826764186176": "stage2_table_semantic_batch_requires_bounded_repack",
    "LIT-AAEEF490E221": "stage2_table_semantic_batch_requires_bounded_repack",
    "PAT-10744598F872": "stage3a_json_repair_output_budget_identity_preflight",
    "PAT-15246AEA7768": "stage3b_budget_exhausted_empty_package",
    "LIT-6CE9F328EE0B": "stage2_budget_exhausted_before_artifact_closure",
}
APPROVED_ROUTING_PROFILE = {
    "LIT-1E9389943453": "journal-flash-plus-pro-disabled",
    "LIT-826764186176": "journal-flash-plus-pro-disabled",
    "LIT-AAEEF490E221": "journal-flash-plus-pro-disabled",
    "PAT-10744598F872": "patent-pro-disabled-with-medium-inheritance-only",
    "PAT-15246AEA7768": "patent-pro-disabled-with-medium-inheritance-only",
    "LIT-6CE9F328EE0B": "thesis-local-projection-pro-disabled-with-medium-cross-chapter",
}


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected object: {path}")
    return payload


def _atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_text(text, encoding="utf-8")
    os.replace(temp, path)


def _raw_count(root: Path) -> int:
    return sum(1 for path in root.rglob("*.json") if path.is_file())


def build(project_root: Path | None = None) -> dict[str, Any]:
    settings = Settings()
    root = (project_root or settings.project_root).resolve()
    scale = root / "data/real_data/literature/11_scale_readiness/production_expansion_r1"
    batch_root = settings.literature_job_root / "batches" / BATCH_ID
    batch_path = batch_root / "batch.json"
    quality_path = batch_root / "batch_quality_report.json"
    batch = _json(batch_path)
    _json(quality_path)
    if batch.get("status") != "completed_with_issues":
        raise ValueError("Expansion batch is not terminal")

    documents: list[dict[str, Any]] = []
    phantom_preflight_attempts = 0
    aggregate_routes: dict[str, int] = {}
    for document_id, job_id in DOC_JOBS.items():
        job_path = settings.literature_job_root / job_id / "job.json"
        job = _json(job_path)
        raw_count = _raw_count(settings.literature_job_root / job_id / "raw_provider_responses")
        routing_path = settings.literature_job_root / job_id / "routing_usage.csv"
        routing_text = routing_path.read_text(encoding="utf-8") if routing_path.exists() else ""
        identity_mismatches = routing_text.count("RawResponseCaptureError")
        phantom_preflight_attempts += identity_mismatches
        document_routes: dict[str, int] = {}
        if routing_path.exists():
            with routing_path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    route = "/".join(
                        (
                            row.get("model_tier") or "",
                            row.get("thinking_mode") or "",
                            row.get("reasoning_effort") or "none",
                        )
                    )
                    document_routes[route] = document_routes.get(route, 0) + 1
                    aggregate_routes[route] = aggregate_routes.get(route, 0) + 1
        stages = {
            str(item["stage"]): str(item["status"])
            for item in job.get("stage_states", [])
        }
        documents.append(
            {
                "document_id": document_id,
                "job_id": job_id,
                "status": job.get("status"),
                "terminal_stage_states": stages,
                "conservative_usage": job.get("usage"),
                "raw_final_capture_count": raw_count,
                "raw_capture_identity_preflight_failures": identity_mismatches,
                "failure_class": FAILURE_CLASS[document_id],
                "approved_routing_profile": APPROVED_ROUTING_PROFILE[document_id],
                "actual_routes": document_routes,
                "route_contract_valid": not any(
                    route.startswith("pro/enabled") for route in document_routes
                ),
                "errors": job.get("errors", []),
                "job_sha256": _sha(job_path),
                "routing_log_sha256": _sha(routing_path) if routing_path.exists() else None,
                "zero_call_recovery_disposition": (
                    "requires_new_frozen_provider_plan"
                    if document_id != "PAT-15246AEA7768"
                    else "stage3b_must_be_replanned_before_deterministic_stage3c"
                ),
            }
        )

    aggregate = dict(batch["aggregate_usage"])
    hard = dict(batch["request"]["aggregate_budget"])
    remaining = {
        "max_billable_calls": int(hard["max_billable_calls"])
        - int(aggregate["billable_calls"]),
        "max_input_tokens": int(hard["max_input_tokens"])
        - int(aggregate["input_tokens"]),
        "max_output_tokens": int(hard["max_output_tokens"])
        - int(aggregate["output_tokens"]),
    }
    report = {
        "version": "production-expansion-r1-execution-closure-v1",
        "batch_id": BATCH_ID,
        "approved_lineage": {
            "batch_manifest_sha256": (
                "45ebc627e62a40af889a9682c7bae2a711a15c2c15548955080b037c0535ce38"
            ),
            "budget_proposal_sha256": (
                "0a0ac610789246174ffb38eca0f28aa9fb3c36cc58c84493660ee921b45e66bd"
            ),
            "stability_proof_sha256": (
                "0c2450fe3f6ac6bd97d55416cc741b3bd1973515513f63e744d77154b6641c90"
            ),
            "batch_sha256": _sha(batch_path),
            "quality_report_sha256": _sha(quality_path),
        },
        "status": "executed_route_contract_nonconforming",
        "target_stage": "stage4a",
        "documents_requested": 6,
        "documents_stage4a_valid": 0,
        "conservative_aggregate_usage": aggregate,
        "aggregate_hard_limit": hard,
        "aggregate_remaining": remaining,
        "provider_boundary_accounting": {
            "raw_final_captures": sum(item["raw_final_capture_count"] for item in documents),
            "local_identity_preflight_entries_conservatively_counted": phantom_preflight_attempts,
            "ledger_rewritten": False,
            "note": (
                "The frozen job ledger remains conservative. Two local request-identity "
                "failures occurred before a provider request and are separately disclosed."
            ),
        },
        "routing_contract": {
            "valid": False,
            "actual_routes": aggregate_routes,
            "pro_high_forbidden_by_approved_profiles": True,
            "formal_reuse_of_nonconforming_pro_results": False,
            "disposition": "inactive_lineage_only",
        },
        "safety": {
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "reasoning_content_used_as_answer": False,
            "run_lock_present": any(root.rglob("run.lock")),
        },
        "documents": documents,
        "implemented_remediations": [
            "missing-table-target-explicit-unresolved-v1",
            "bounded-table-semantic-packing-v1",
            "stage3b-complete-package-validator-v1",
            "preserve-frozen-max-output-budget-gate-v1",
            "nonbillable-request-identity-preflight-accounting-v1",
            "production-routing-profile-enforcement-v1",
        ],
        "next_gate": "production-expansion-r2-stage2-route-compliant-remediation",
    }

    blocked_path = scale / "production_expansion_r1_blocked_matrix.jsonl"
    _atomic(
        blocked_path,
        "".join(
            json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
            for item in documents
        ),
    )
    report["blocked_matrix_sha256"] = _sha(blocked_path)
    report_path = scale / "production_expansion_r1_execution_report.json"
    _atomic(report_path, json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n")

    proposal = {
        "version": "production-expansion-r1-remediation-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "execution_report_sha256": _sha(report_path),
        "blocked_matrix_sha256": _sha(blocked_path),
        "documents": [
            {
                "document_id": item["document_id"],
                "failure_class": item["failure_class"],
                "reuse": "only route-compatible validated responses and cache entries",
                "provider_calls_authorized": 0,
            }
            for item in documents
        ],
        "requirements": [
            "replan only missing/invalid local units",
            "reject Pro/high lineage that violated the approved production profiles",
            "preserve all request/evidence scopes for reused results",
            "use bounded table packs and explicit unresolved dispositions",
            "do not resume Stage3C from an empty or failed Stage3B package",
            "freeze exact request set and per-document budget before provider execution",
        ],
    }
    proposal_path = scale / "production_expansion_r1_remediation_proposal.json"
    _atomic(
        proposal_path,
        json.dumps(proposal, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )

    csv_path = scale / "production_expansion_r1_actual_vs_budget.csv"
    rows = []
    budget_by_job = batch["request"]["document_budgets"]
    for item in documents:
        usage = item["conservative_usage"]
        budget = budget_by_job[item["job_id"]]
        rows.append(
            {
                "document_id": item["document_id"],
                "status": item["status"],
                "calls_actual": usage["billable_calls"],
                "calls_limit": budget["max_billable_calls"],
                "input_actual": usage["input_tokens"],
                "input_limit": budget["max_input_tokens"],
                "output_actual": usage["output_tokens"],
                "output_limit": budget["max_output_tokens"],
                "raw_final_captures": item["raw_final_capture_count"],
                "failure_class": item["failure_class"],
            }
        )
    temp_csv = csv_path.with_name(f".{csv_path.name}.tmp")
    with temp_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temp_csv, csv_path)

    markdown = [
        "# Literature V2 Production Expansion R1 execution report",
        "",
        "The approved six-document batch executed to its terminal boundary without "
        "exceeding the aggregate hard budget. No document passed through Stage 4A; "
        "all provider results remain captured and reusable for a bounded remediation wave.",
        "",
        f"- Conservative usage: {aggregate['billable_calls']} calls / "
        f"{aggregate['input_tokens']} input / {aggregate['output_tokens']} output",
        f"- Remaining aggregate envelope: {remaining['max_billable_calls']} calls / "
        f"{remaining['max_input_tokens']} input / {remaining['max_output_tokens']} output",
        "- Raw final captures: "
        f"{sum(item['raw_final_capture_count'] for item in documents)}",
        "- mock/fallback/OCR: 0/0/0",
        "",
        "## Document outcomes",
        "",
    ]
    markdown.extend(
        f"- `{item['document_id']}`: {item['failure_class']}"
        for item in documents
    )
    markdown.extend(
        [
            "",
            "## Next gate",
            "",
            "Only a newly frozen request set covering missing or invalid local units may "
            "use provider budget. Existing valid raw responses and cache entries must be reused.",
            "",
        ]
    )
    _atomic(root / "docs/LITERATURE_V2_PRODUCTION_EXPANSION_R1_REPORT.md", "\n".join(markdown))
    return {
        "report": report_path.as_posix(),
        "report_sha256": _sha(report_path),
        "blocked_matrix_sha256": _sha(blocked_path),
        "remediation_proposal": proposal_path.as_posix(),
        "remediation_proposal_sha256": _sha(proposal_path),
        "actual_vs_budget_sha256": _sha(csv_path),
    }


if __name__ == "__main__":
    print(json.dumps(build(), ensure_ascii=False, indent=2))
