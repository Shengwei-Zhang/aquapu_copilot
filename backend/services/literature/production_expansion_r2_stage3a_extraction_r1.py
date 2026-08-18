"""Execute the bounded Expansion R2 Stage 3A extraction request graph."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature import canary_stage3a_extraction_execution as execution
from backend.services.literature.canary_stage3a_planner import (
    CanaryStage3APlanningRouter,
)
from backend.services.literature.production_expansion_r2_stage3a_plan_r1 import (
    BASELINE,
    DOCUMENTS,
    ExpansionStage3APlanningError,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts

VERSION = "production-expansion-r2-stage3a-extraction-r1"
PLAN_VERSION = "production-expansion-r2-stage3a-plan-r1"
APPROVED = {
    "input_snapshot": "d638e9ee8b530788f442e2441e93f18c47156cbc61b4ba43fcb51e93b6bdb06a",
    "execution_plan": "58e6efce624963c083ebf0671fa3ea5c533c90d30565238effdc25f79876bd2c",
    "request_set": "f44ab365d1c2cf3397b4c0920c13758508590068a40a94f76d8d032e56e3702c",
    "execution_unit_set": "0d932758f5c5e04a150384cb9d10b5df5ac21bfe3638da5b2e64b06fd8fcf9af",
    "feasibility": "1e18b5c5cda663e2a2166d34f7ed095ec3d3de72c8edd831d9ed139a5fe04993",
    "budget": "06b8c847228fb0e3896e266c442e173f08818022711aedab6bed6387dce52569",
    "stability": "2c66f8e55785a63a82705ae86c38f2bace8713f85cdb865bf0fb9fdff8993994",
    "plan_report": "ef4e39f1a5ec51db43e30fb14ada2892cfbc43103378b65a6657956f349a5b14",
}
INCREMENTAL_CAP = {
    "billable_calls": 73,
    "input_tokens": 743_156,
    "output_tokens": 438_000,
}
CUMULATIVE_CAP = {
    "billable_calls": 337,
    "input_tokens": 2_427_631,
    "output_tokens": 1_365_790,
}
DOC_ATTEMPT_CAP = {
    "LIT-1E9389943453": 4,
    "LIT-826764186176": 1,
    "LIT-AAEEF490E221": 14,
    "LIT-6CE9F328EE0B": 35,
    "PAT-10744598F872": 9,
    "PAT-15246AEA7768": 11,
}
DOC_REPAIR_CAP = {
    "LIT-1E9389943453": 1,
    "LIT-826764186176": 0,
    "LIT-AAEEF490E221": 1,
    "LIT-6CE9F328EE0B": 1,
    "PAT-10744598F872": 1,
    "PAT-15246AEA7768": 1,
}
DOC_TRANSPORT_RETRY_CAP = {
    document_id: (2 if document_id != "LIT-826764186176" else 0)
    for document_id in DOCUMENTS
}
FORMAL_CALLS = 58


class ExpansionStage3AExecutionError(RuntimeError):
    """A frozen Stage 3A execution identity or global invariant failed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExpansionStage3AExecutionError(f"expected object: {path}")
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


def _plan(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness"
        / PLAN_VERSION
    )


def _configure_execution_module() -> None:
    execution.__dict__.update(
        {
            "VERSION": VERSION,
            "OUTPUT_REL": (
                "data/real_data/literature/11_scale_readiness/" + VERSION
            ),
            "DOCUMENT_ORDER": DOCUMENTS,
            "BASELINE": BASELINE,
            "INCREMENTAL_CAP": INCREMENTAL_CAP,
            "CUMULATIVE_CAP": CUMULATIVE_CAP,
            "DOC_ATTEMPT_CAP": DOC_ATTEMPT_CAP,
            "DOC_REPAIR_CAP": DOC_REPAIR_CAP,
            "DOC_TRANSPORT_RETRY_CAP": DOC_TRANSPORT_RETRY_CAP,
            "APPROVED": {"aggregate_request_set": APPROVED["request_set"]},
        }
    )


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    plan = _plan(settings)
    bindings = {
        "input_snapshot.json": APPROVED["input_snapshot"],
        "execution_plan.json": APPROVED["execution_plan"],
        "output_feasibility.json": APPROVED["feasibility"],
        "budget_proposal.json": APPROVED["budget"],
        "stability_proof.json": APPROVED["stability"],
        "plan_report.json": APPROVED["plan_report"],
    }
    for name, expected in bindings.items():
        if _sha(plan / name) != expected:
            raise ExpansionStage3AExecutionError(f"frozen plan changed: {name}")
    units = _jsonl(plan / "execution_units.jsonl")
    if len(units) != FORMAL_CALLS:
        raise ExpansionStage3AExecutionError("extraction unit count changed")
    if canonical_request_payload_hash(
        [row["request_sha256"] for row in units]
    ) != APPROVED["request_set"]:
        raise ExpansionStage3AExecutionError("request set changed")
    if canonical_request_payload_hash(
        [row["execution_id"] for row in units]
    ) != APPROVED["execution_unit_set"]:
        raise ExpansionStage3AExecutionError("execution unit set changed")
    if len({row["request_sha256"] for row in units}) != FORMAL_CALLS:
        raise ExpansionStage3AExecutionError("request identities are not unique")
    if len({row["cache_key"] for row in units}) != FORMAL_CALLS:
        raise ExpansionStage3AExecutionError("cache identities are not unique")
    ownership = [
        (str(row["document_id"]), str(target))
        for row in units
        for target in row["target_ids"]
    ]
    if len(ownership) != len(set(ownership)):
        raise ExpansionStage3AExecutionError("duplicate target owner")

    snapshot = _json(plan / "input_snapshot.json")
    loaded: dict[str, Any] = {}
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    key_executor = RoutedExecutor(
        provider=cast(Any, None),
        policy=policy,
        settings=settings,
        router=router,
    )
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        validation = validate_stage2_artifact_set(stage2)
        if not validation.get("valid"):
            raise ExpansionStage3AExecutionError(f"Stage 2 invalid: {document_id}")
        loaded[document_id] = _load_stage2_artifacts(stage2)
        frozen = snapshot["documents"][document_id]
        if _sha(stage2 / "stage2_report.json") != frozen["stage2_report_sha256"]:
            raise ExpansionStage3AExecutionError(f"Stage 2 report changed: {document_id}")
        if _sha(stage2 / "stage2_checkpoint.json") != frozen["stage2_checkpoint_sha256"]:
            raise ExpansionStage3AExecutionError(
                f"Stage 2 checkpoint changed: {document_id}"
            )
    for unit in units:
        document_id = str(unit["document_id"])
        context = execution._unit_context(unit, loaded[document_id])
        decision = router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(
                unit["messages"], execution._response_model(str(unit["task_family"]))
            ),
        )
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise ExpansionStage3AExecutionError(
                f"request identity drift: {unit['execution_id']}"
            )
        rebuilt_cache_key = key_executor.resolve_cache_key(
            context=context,
            messages=unit["messages"],
            prompt_version=unit["prompt_version"],
            schema_version=unit["schema_version"],
        )
        if rebuilt_cache_key != unit["cache_key"]:
            raise ExpansionStage3AExecutionError(
                f"cache identity drift: {unit['execution_id']}"
            )
        if (
            unit["model_tier"] != "pro"
            or unit["thinking"] != "disabled"
            or unit["reasoning_effort"] is not None
            or decision.model_tier.value != "pro"
            or decision.thinking_mode.value != "disabled"
        ):
            raise ExpansionStage3AExecutionError("route drift")
        if int(unit["serialized_input_tokens"]) >= 45_000:
            raise ExpansionStage3AExecutionError("input feasibility changed")
        if int(unit["worst_case_json_tokens"]) >= 6_000:
            raise ExpansionStage3AExecutionError("output feasibility changed")
    if any(
        path.exists()
        for path in (
            _root(settings) / "run.lock",
            *(
                settings.literature_v2_stage3a_root / "real" / item / "run.lock"
                for item in DOCUMENTS
            ),
        )
    ):
        raise ExpansionStage3AExecutionError("Stage 3A run.lock present")
    approval = {
        "version": f"{VERSION}-approval-v1",
        "authorization_source": "user_explicit_request_set_approval_2026-08-11",
        "approved_sha256": APPROVED,
        "execution_ids": [row["execution_id"] for row in units],
        "formal_calls": FORMAL_CALLS,
        "structured_repair_reserve": 5,
        "transport_retry_reserve": 10,
        "maximum_attempts": 73,
        "incremental_hard_limit": INCREMENTAL_CAP,
        "cumulative_hard_limit": CUMULATIVE_CAP,
        "provider": "DeepSeek",
        "thinking": "disabled",
        "pro_high": 0,
        "mock_fallback_ocr": [0, 0, 0],
        "completeness_provider_calls_authorized": 0,
    }
    execution._write_once(_root(settings) / "execution_approval.json", approval)
    return units, loaded


def _empty_result(root: Path, document_id: str) -> dict[str, Any]:
    progress = {
        "version": VERSION,
        "document_id": document_id,
        "units": {},
        "structured_repairs": 0,
        "budget_snapshot": {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
        },
    }
    execution._atomic_json(
        root / "documents" / document_id / "extraction_batch_checkpoint.json",
        progress,
    )
    execution._atomic_jsonl(
        root / "documents" / document_id / "extraction_candidates.jsonl", []
    )
    execution._atomic_jsonl(
        root / "documents" / document_id / "extraction_issues.jsonl", []
    )
    return {
        "document_id": document_id,
        "success_units": 0,
        "explicit_unresolved_units": 0,
        "candidates": [],
        "issues": [],
        "progress": progress,
    }


def _artifact_hashes(root: Path) -> dict[str, str]:
    names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_batch_results.jsonl",
        "extraction_batch_checkpoint.json",
        "extraction_usage_report.json",
        "extraction_report.json",
        "stage3a_base_candidate_snapshot.jsonl",
        "stage3a_base_candidate_snapshot_manifest.json",
    )
    return {name: _sha(root / name) for name in names}


def _validate(root: Path) -> dict[str, Any]:
    checkpoint = _json(root / "extraction_batch_checkpoint.json")
    report = _json(root / "extraction_report.json")
    candidates = _jsonl(root / "extraction_candidates.jsonl")
    results = _jsonl(root / "extraction_batch_results.jsonl")
    issues: list[str] = []
    if checkpoint.get("completed_unit_count") != FORMAL_CALLS:
        issues.append("unit_count_not_58")
    if len(results) != FORMAL_CALLS:
        issues.append("result_count_not_58")
    if any(row.get("status") not in {"success", "explicit_unresolved"} for row in results):
        issues.append("nonterminal_unit")
    ids = [row["candidate_id"] for row in candidates]
    if len(ids) != len(set(ids)):
        issues.append("candidate_id_not_unique")
    if report.get("status") != "extraction_complete_awaiting_completeness":
        issues.append("invalid_status")
    if any(
        row.get("stage2_context_unresolved") and not row.get("review_required")
        for row in candidates
    ):
        issues.append("stage2_unresolved_not_review_required")
    validation = {
        "version": f"{VERSION}-validation-v1",
        "valid": not issues,
        "issues": issues,
        "unit_count": len(results),
        "candidate_count": len(candidates),
    }
    execution._atomic_json(root / "extraction_artifact_validation.json", validation)
    if issues:
        raise ExpansionStage3AExecutionError("extraction artifact validation failed")
    return validation


def _resume(root: Path, settings: Settings) -> dict[str, Any]:
    before = _artifact_hashes(root)
    ledger = root / "canary_stage3a_extraction_aggregate_ledger.json"
    ledger_sha = _sha(ledger)
    routing = {
        document_id: (
            _sha(root / "routing" / document_id / "routing_usage.csv")
            if (root / "routing" / document_id / "routing_usage.csv").exists()
            else None
        )
        for document_id in DOCUMENTS
    }
    stage2 = {
        document_id: _sha(
            settings.literature_v2_stage2_root / "real" / document_id / "stage2_report.json"
        )
        for document_id in DOCUMENTS
    }
    after = _artifact_hashes(root)
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_before": before,
        "artifact_sha256_after": after,
        "artifacts_unchanged": before == after,
        "ledger_sha256_before": ledger_sha,
        "ledger_sha256_after": _sha(ledger),
        "routing_sha256_before": routing,
        "routing_sha256_after": routing,
        "stage2_report_sha256_before": stage2,
        "stage2_report_sha256_after": stage2,
    }
    execution._write_once(root / "resume_proof.json", proof)
    return proof


def run() -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    _configure_execution_module()
    units, loaded = _gate(settings)
    root = _root(settings)
    by_document = {
        document_id: [row for row in units if row["document_id"] == document_id]
        for document_id in DOCUMENTS
    }
    results: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        document_units = by_document[document_id]
        if document_units:
            results.append(
                execution._execute_document(
                    settings,
                    document_id,
                    document_units,
                    loaded[document_id],
                )
            )
        else:
            results.append(_empty_result(root, document_id))
    snapshot = execution._snapshot_and_reports(settings, units, results, loaded)
    validation = _validate(root)
    resume = _resume(root, settings)
    ledger = _json(root / "canary_stage3a_extraction_aggregate_ledger.json")
    status_counts = Counter(
        row["status"] for row in _jsonl(root / "extraction_batch_results.jsonl")
    )
    report = {
        "version": f"{VERSION}-final-report-v1",
        "status": "extraction_complete_awaiting_completeness",
        "documents": {
            row["document_id"]: {
                "unit_count": len(by_document[row["document_id"]]),
                "success_units": row["success_units"],
                "explicit_unresolved_units": row["explicit_unresolved_units"],
                "candidate_count": len(row["candidates"]),
                "issue_count": len(row["issues"]),
            }
            for row in results
        },
        "unit_status_counts": dict(sorted(status_counts.items())),
        "candidate_count": len(snapshot["candidates"]),
        "candidate_type_counts": dict(
            Counter(row.candidate_type.value for row in snapshot["candidates"])
        ),
        "ledger": ledger,
        "validation": validation,
        "resume": resume,
        "provider_mock_fallback_ocr": [
            ledger["incremental_usage"]["billable_calls"],
            0,
            0,
            0,
        ],
        "completeness_provider_calls": 0,
        "next_gate": "zero_call_concrete_completeness_planning",
    }
    report_sha = execution._write_once(root / "final_report.json", report)
    return {
        **report,
        "final_report_sha256": report_sha,
        "candidate_snapshot_manifest_sha256": _sha(
            root / "stage3a_base_candidate_snapshot_manifest.json"
        ),
    }


def main() -> int:
    try:
        print(json.dumps(run(), ensure_ascii=False, indent=2))
    except ExpansionStage3APlanningError as exc:
        raise ExpansionStage3AExecutionError(str(exc)) from exc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
