"""Freeze the remaining pre-scale R2 Stage 3A completeness frontier locally."""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import CompletenessAuditResponse
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.production_expansion_pre_scale_r2_shared_runner import (
    DOCUMENTS,
    _planning_settings,
    _run_stage,
    _sha,
    _tree_sha,
    _validation,
)
from backend.services.literature.production_expansion_r2_planner import (
    _canonical_sha,
    _raw_replay_map,
)
from backend.services.literature.production_jobs import (
    LiteratureProductionJobService,
    _ProductionProfileRouter,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage3a-completeness-plan-r1"
OUTPUT_REVISION = "stage3a-completeness-plan-r1"
RECOVERY_PLAN_REVISION = "stage3a-recovery-plan-r1-revision1"
RECOVERY_EXECUTION_REVISION = "stage3a-recovery-execution-r1"
APPROVED_REQUEST_SET_SHA256 = (
    "c446f6ac5e855a8b93912d8b80e2896fc8f465b02437856a93e0ce78da71dc4c"
)
APPROVED_EXECUTION_UNIT_SET_SHA256 = (
    "8fe0a53b2c69f71199d753bf7ee0d1e8bc0453ba16bddaa60b6e9fec62c30094"
)
RECOVERY_EXECUTION_REPORT_SHA256 = (
    "8d109a5b92d58cd407532ea4ebddc91d4f9d9412887f7663922bff693ea25196"
)
RECOVERY_EXECUTION_CHECKPOINT_SHA256 = (
    "4a8b7db8ae5c74264257cea58f5214acb2bc49bab0362cde3317394835c462cd"
)
BASELINE = {
    "billable_calls": 109,
    "input_tokens": 706_179,
    "output_tokens": 208_899,
}
COMPLETED_DOCUMENT = "LIT-04E2B784D659"


class CompletenessPlanningError(RuntimeError):
    """A frozen input or deterministic completeness identity changed."""


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _write_once(path: Path, payload: Any) -> str:
    content = _json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != content:
            raise CompletenessPlanningError(f"write-once artifact changed: {path}")
        return _sha(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return _sha(path)


def _write_jsonl_once(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_json_bytes(row) for row in rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != content:
            raise CompletenessPlanningError(f"write-once artifact changed: {path}")
        return _sha(path)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return _sha(path)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


class _CompletenessEnumerationProvider:
    """Replay saved output and locally close only missing completeness requests."""

    last_call_metrics: ProviderCallMetrics | None = None

    def __init__(self, replay: dict[str, str]) -> None:
        self.replay = replay
        self.bound: dict[str, Any] = {}
        self.captured: list[dict[str, Any]] = []
        self.provider_calls = 0

    def bind_execution(self, **kwargs: Any) -> None:
        self.bound = kwargs

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del timeout_seconds, max_retries
        request_sha = canonical_request_payload_hash(payload)
        if request_sha in self.replay:
            return self.replay[request_sha]
        if response_model is not CompletenessAuditResponse:
            raise CompletenessPlanningError(
                f"non-completeness request remains: {response_model.__name__}"
            )
        context = self.bound.get("context")
        decision = self.bound.get("decision")
        cache_key = self.bound.get("cache_key")
        if context is None or decision is None or not cache_key:
            raise CompletenessPlanningError("executor request was not fully bound")
        messages = payload.get("messages") or []
        user_content = next(
            (
                str(row.get("content") or "")
                for row in reversed(messages)
                if row.get("role") == "user"
            ),
            "",
        )
        try:
            projection = json.loads(user_content)
        except ValueError:
            object_start = user_content.find("{")
            if object_start < 0:
                raise CompletenessPlanningError(
                    "completeness projection contains no JSON object"
                ) from None
            try:
                projection, _ = json.JSONDecoder().raw_decode(
                    user_content[object_start:]
                )
            except ValueError as exc:
                raise CompletenessPlanningError(
                    "completeness projection is not JSON"
                ) from exc
        if not isinstance(projection, dict):
            raise CompletenessPlanningError("completeness projection is not an object")
        evidence_ids = sorted(set(re.findall(r"EVD-[A-Z0-9]+", user_content)))
        table_ids = sorted(set(re.findall(r"TBL-[A-Z0-9]+", user_content)))
        metadata = context.metadata or {}
        worst_case = min(5_900, 450 + min(15, len(evidence_ids)) * 340)
        self.captured.append(
            {
                "execution_id": (
                    f"PRE-SCALE-R2-COMP-{context.document_id}-"
                    f"{request_sha[:16].upper()}"
                ),
                "document_id": context.document_id,
                "task": context.task_type.value,
                "audit_unit_id": projection.get("audit_unit_id"),
                "context_pack_id": projection.get("context_pack_id"),
                "canonical_request_sha256": request_sha,
                "cache_key": cache_key,
                "dependency_sha256": _canonical_sha(projection),
                "response_schema": response_model.__name__,
                "model": payload.get("model"),
                "model_tier": decision.model_tier.value,
                "thinking_mode": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "configured_max_output_tokens": int(payload.get("max_tokens") or 0),
                "serialized_input_tokens": estimate_serialized_request_tokens(payload),
                "worst_case_json_tokens": worst_case,
                "routing_policy_version": decision.routing_policy_version,
                "context_metadata_sha256": _canonical_sha(metadata),
                "route_class": metadata.get("audit_route_class"),
                "reasons": sorted(metadata.get("audit_reasons") or []),
                "evidence_whitelist": evidence_ids,
                "evidence_scope_sha256": _canonical_sha(evidence_ids),
                "table_whitelist": table_ids,
                "provider_calls": 0,
            }
        )
        return json.dumps({"misses": [], "notes": []}, ensure_ascii=False)


def _enumerate_document(
    settings: Settings,
    *,
    document_id: str,
    job_id: str,
    profile: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    job_root = settings.literature_job_root / job_id
    with tempfile.TemporaryDirectory(prefix=f"pre-scale-r2-complete-{document_id}-") as name:
        temporary = Path(name)
        planning = _planning_settings(
            settings,
            temporary,
            document_id=document_id,
            job_root=job_root,
        )
        provider = _CompletenessEnumerationProvider(
            _raw_replay_map(job_root / "raw_provider_responses")
        )
        executor = RoutedExecutor(
            provider=provider,
            policy=load_routing_policy(planning),
            settings=planning,
            router=_ProductionProfileRouter(planning, profile),
        )
        result = _run_stage(
            planning,
            document_id=document_id,
            job_root=job_root,
            stage="stage3a",
            executor=executor,
            budget=RealAPIBudget(
                max_billable_calls=999,
                max_input_tokens=999_999_999,
                max_output_tokens=999_999_999,
            ),
        )
        if provider.provider_calls:
            raise CompletenessPlanningError("planning contacted a provider")
        validation = _validation(planning, document_id, "stage3a")
        if not validation.get("valid"):
            raise CompletenessPlanningError(
                f"zero-call completeness simulation did not close {document_id}: "
                f"{result.report.errors or validation.get('issues')}"
            )
        progress_path = (
            planning.literature_v2_stage3a_root
            / "real"
            / document_id
            / "stage3a_completeness_audit_progress.json"
        )
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        summary = {
            "planned_units": int(progress.get("planned_units") or 0),
            "python_covered_units": int(progress.get("python_covered_units") or 0),
            "provider_required_units": int(progress.get("provider_required_units") or 0),
            "already_reusable_provider_units": (
                int(progress.get("provider_required_units") or 0) - len(provider.captured)
            ),
            "remaining_provider_units": len(provider.captured),
            "simulated_stage3a_valid": True,
        }
        return provider.captured, summary


def _adjudicate_execution(
    settings: Settings, approved_units: list[dict[str, Any]]
) -> tuple[str, str]:
    root = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
        / RECOVERY_EXECUTION_REVISION
    )
    report_path = root / "execution_report.json"
    checkpoint_path = root / "execution_checkpoint.json"
    if _sha(report_path) != RECOVERY_EXECUTION_REPORT_SHA256:
        raise CompletenessPlanningError("recovery execution report changed")
    if _sha(checkpoint_path) != RECOVERY_EXECUTION_CHECKPOINT_SHA256:
        raise CompletenessPlanningError("recovery execution checkpoint changed")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    approved_shas = {str(row["canonical_request_sha256"]) for row in approved_units}
    attempts = checkpoint.get("attempts") or []
    dynamic_repairs = [
        row
        for row in attempts
        if row.get("request_class") == "structured_repair"
        and row.get("request_sha256") not in approved_shas
    ]
    transport_retries = [
        row for row in attempts if row.get("attempt_class") == "transport_retry"
    ]
    adjudication = {
        "version": "stage3a-recovery-execution-accounting-adjudication-v1",
        "status": "resolved_without_provider",
        "original_execution_report_sha256": RECOVERY_EXECUTION_REPORT_SHA256,
        "original_execution_checkpoint_sha256": RECOVERY_EXECUTION_CHECKPOINT_SHA256,
        "approved_request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "approved_formal_request_count": len(approved_shas),
        "provider_attempts_added": len(attempts),
        "formal_unique_requests_attempted": len(
            {
                row.get("request_sha256")
                for row in attempts
                if row.get("request_sha256") in approved_shas
            }
        ),
        "transport_retry_attempts": len(transport_retries),
        "dynamic_structured_repair_attempts": len(dynamic_repairs),
        "misclassified_request_sha256": (
            "26ed024f37985b7d2a3d575d51f4d2d4b0d94d59b78ff4646a57f53bb763fdb0"
        ),
        "misclassification_reason": (
            "approved formal frontier request had task=json_repair; it did not consume "
            "the post-frontier dynamic structured-repair reserve"
        ),
        "ledger_changed": False,
        "raw_responses_changed": False,
        "semantic_results_changed": False,
        "provider_calls_added": 0,
    }
    adjudication_sha = _write_once(root / "execution_accounting_adjudication.json", adjudication)
    revised = {
        **report,
        "version": f"{report['version']}-report-revision1",
        "structured_repairs": 0,
        "transport_retries": len(transport_retries),
        "original_execution_report_sha256": RECOVERY_EXECUTION_REPORT_SHA256,
        "accounting_adjudication_sha256": adjudication_sha,
        "report_revision_only": True,
    }
    revised_sha = _write_once(root / "execution_report_revision1.json", revised)
    return adjudication_sha, revised_sha


def _build(settings: Settings) -> dict[str, Any]:
    base_root = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
    )
    recovery_plan = base_root / RECOVERY_PLAN_REVISION
    recovery_execution = base_root / RECOVERY_EXECUTION_REVISION
    units_path = recovery_plan / "remaining_extraction_units.jsonl"
    approved_units = _read_jsonl(units_path)
    if (
        _canonical_sha([row["canonical_request_sha256"] for row in approved_units])
        != APPROVED_REQUEST_SET_SHA256
    ):
        raise CompletenessPlanningError("approved recovery request set changed")
    if (
        _canonical_sha([row["execution_id"] for row in approved_units])
        != APPROVED_EXECUTION_UNIT_SET_SHA256
    ):
        raise CompletenessPlanningError("approved recovery execution set changed")
    checkpoint = json.loads(
        (recovery_execution / "execution_checkpoint.json").read_text(encoding="utf-8")
    )
    usage = checkpoint.get("aggregate_usage") or {}
    if {key: int(usage.get(key, -1)) for key in BASELINE} != BASELINE:
        raise CompletenessPlanningError("current ledger baseline changed")
    if list(settings.project_root.rglob("run.lock")):
        raise CompletenessPlanningError("run.lock present")
    accounting_sha, revised_report_sha = _adjudicate_execution(settings, approved_units)

    jobs = LiteratureProductionJobService(settings)
    aggregate = Counter[str]()
    documents: dict[str, Any] = {}
    units: list[dict[str, Any]] = []
    for document_id, job_id, profile in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        stage3a = settings.literature_v2_stage3a_root / "real" / document_id
        if not validate_stage2_artifact_set(stage2).get("valid"):
            raise CompletenessPlanningError(f"Stage 2 invalid: {document_id}")
        record = jobs.store.read(job_id)
        for key in BASELINE:
            aggregate[key] += int(record.usage.get(key, 0))
        candidates_path = stage3a / "extraction_candidates.jsonl"
        candidates = _read_jsonl(candidates_path)
        candidate_types = Counter(str(row.get("candidate_type")) for row in candidates)
        candidate_statuses = Counter(str(row.get("validation_status")) for row in candidates)
        if document_id == COMPLETED_DOCUMENT:
            if not _validation(settings, document_id, "stage3a").get("valid"):
                raise CompletenessPlanningError("completed Stage 3A document became invalid")
            captured: list[dict[str, Any]] = []
            summary = {
                "planned_units": 1,
                "python_covered_units": 0,
                "provider_required_units": 1,
                "already_reusable_provider_units": 1,
                "remaining_provider_units": 0,
                "simulated_stage3a_valid": True,
            }
        else:
            captured, summary = _enumerate_document(
                settings,
                document_id=document_id,
                job_id=job_id,
                profile=profile,
            )
            units.extend(captured)
        documents[document_id] = {
            "job_id": job_id,
            "routing_profile": profile,
            "stage2_artifact_sha256": _tree_sha(stage2),
            "stage3a_partial_artifact_sha256": _tree_sha(stage3a),
            "candidate_artifact_sha256": _sha(candidates_path),
            "candidate_count": len(candidates),
            "candidate_type_counts": dict(sorted(candidate_types.items())),
            "candidate_status_counts": dict(sorted(candidate_statuses.items())),
            "cache_tree_sha256": _tree_sha(settings.literature_job_root / job_id / "cache"),
            "raw_response_tree_sha256": _tree_sha(
                settings.literature_job_root / job_id / "raw_provider_responses"
            ),
            "completeness": summary,
        }
    if dict(aggregate) != BASELINE:
        raise CompletenessPlanningError(f"job ledger aggregate changed: {dict(aggregate)}")
    units.sort(key=lambda row: (row["document_id"], row["execution_id"]))
    if len({row["execution_id"] for row in units}) != len(units):
        raise CompletenessPlanningError("duplicate completeness execution ID")
    if len({row["canonical_request_sha256"] for row in units}) != len(units):
        raise CompletenessPlanningError("duplicate completeness request identity")
    if len({row["cache_key"] for row in units}) != len(units):
        raise CompletenessPlanningError("completeness cache collision")
    if any(
        int(row["serialized_input_tokens"]) >= 45_000
        or int(row["worst_case_json_tokens"]) > 6_000
        or row["model_tier"] not in {"flash", "pro"}
        or row["reasoning_effort"] == "high"
        for row in units
    ):
        raise CompletenessPlanningError("completeness feasibility or route gate failed")
    serialized = sum(int(row["serialized_input_tokens"]) for row in units)
    configured_output = sum(int(row["configured_max_output_tokens"]) for row in units)
    formal_calls = len(units)
    structured_reserve = min(3, max(1, math.ceil(formal_calls * 0.10))) if units else 0
    transport_reserve = min(5, max(2, math.ceil(formal_calls * 0.15))) if units else 0
    max_input = max((int(row["serialized_input_tokens"]) for row in units), default=0)
    max_output = max((int(row["configured_max_output_tokens"]) for row in units), default=0)
    reserve_calls = structured_reserve + transport_reserve
    incremental = {
        "billable_calls": formal_calls + reserve_calls,
        "input_tokens": math.ceil(serialized * 1.35)
        + reserve_calls * math.ceil(max_input * 1.35),
        "output_tokens": configured_output + reserve_calls * max_output,
    }
    return {
        "accounting_adjudication_sha256": accounting_sha,
        "revised_execution_report_sha256": revised_report_sha,
        "documents": documents,
        "units": units,
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "awaiting_explicit_request_set_and_budget_approval",
            "baseline": BASELINE,
            "formal_completeness_calls": formal_calls,
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": incremental["billable_calls"],
            "serialized_input_tokens": serialized,
            "configured_output_tokens": configured_output,
            "planning_input_multiplier": 1.35,
            "incremental_hard_limit": incremental,
            "suggested_cumulative_hard_limit": {
                key: BASELINE[key] + incremental[key] for key in BASELINE
            },
            "stage3b_calls_authorized": 0,
            "unused_reserve_not_transferable": True,
        },
    }


def plan() -> dict[str, Any]:
    settings = Settings()
    output = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
        / OUTPUT_REVISION
    )
    builds = [_build(settings) for _ in range(3)]
    projections = [
        {
            "accounting_adjudication_sha256": row["accounting_adjudication_sha256"],
            "revised_execution_report_sha256": row["revised_execution_report_sha256"],
            "documents": row["documents"],
            "units": row["units"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    stability_hashes = [_canonical_sha(row) for row in projections]
    if len(set(stability_hashes)) != 1:
        raise CompletenessPlanningError("three-run completeness plan is not stable")
    built = builds[0]
    input_sha = _write_once(
        output / "input_snapshot.json",
        {
            "version": f"{VERSION}-input-v1",
            "recovery_execution_report_sha256": RECOVERY_EXECUTION_REPORT_SHA256,
            "recovery_execution_checkpoint_sha256": RECOVERY_EXECUTION_CHECKPOINT_SHA256,
            "accounting_adjudication_sha256": built["accounting_adjudication_sha256"],
            "revised_execution_report_sha256": built["revised_execution_report_sha256"],
            "ledger": BASELINE,
            "documents": built["documents"],
            "provider_calls_added": 0,
        },
    )
    units_sha = _write_jsonl_once(output / "completeness_units.jsonl", built["units"])
    request_set_sha = _canonical_sha(
        [row["canonical_request_sha256"] for row in built["units"]]
    )
    unit_set_sha = _canonical_sha([row["execution_id"] for row in built["units"]])
    feasibility_sha = _write_once(
        output / "output_feasibility.json",
        {
            "version": f"{VERSION}-feasibility-v1",
            "request_count": len(built["units"]),
            "all_input_below_45000": all(
                int(row["serialized_input_tokens"]) < 45_000 for row in built["units"]
            ),
            "all_worst_case_json_at_most_6000": all(
                int(row["worst_case_json_tokens"]) <= 6_000 for row in built["units"]
            ),
            "maximum_serialized_input_tokens": max(
                (int(row["serialized_input_tokens"]) for row in built["units"]),
                default=0,
            ),
            "maximum_worst_case_json_tokens": max(
                (int(row["worst_case_json_tokens"]) for row in built["units"]),
                default=0,
            ),
            "pro_high_requests": sum(
                row["reasoning_effort"] == "high" for row in built["units"]
            ),
            "provider_calls_added": 0,
        },
    )
    plan_payload = {
        "version": f"{VERSION}-execution-plan-v1",
        "status": "awaiting_explicit_request_set_and_budget_approval",
        "input_snapshot_sha256": input_sha,
        "execution_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "formal_request_count": len(built["units"]),
        "route_distribution": dict(
            sorted(
                Counter(
                    f"{row['model_tier']}/{row['thinking_mode']}/{row['reasoning_effort']}"
                    for row in built["units"]
                ).items()
            )
        ),
        "same_wave_dependency": False,
        "stage3b_authorized": False,
        "provider_calls_added": 0,
    }
    plan_sha = _write_once(output / "execution_plan.json", plan_payload)
    budget_sha = _write_once(
        output / "budget_proposal.json",
        {
            **built["budget"],
            "execution_plan_sha256": plan_sha,
            "request_set_sha256": request_set_sha,
        },
    )
    stability_sha = _write_once(
        output / "stability_proof.json",
        {
            "version": f"{VERSION}-stability-v1",
            "run_projection_sha256": stability_hashes,
            "stable": True,
            "ledger_unchanged": True,
            "provider_calls_added": 0,
        },
    )
    report = {
        "version": f"{VERSION}-report-v1",
        "status": "awaiting_explicit_request_set_and_budget_approval",
        "provider_calls_added": 0,
        "completed_stage3a_documents": [COMPLETED_DOCUMENT],
        "remaining_documents": [
            document_id
            for document_id, _, _ in DOCUMENTS
            if document_id != COMPLETED_DOCUMENT
        ],
        "provider_units": len(built["units"]),
        "route_distribution": plan_payload["route_distribution"],
        "serialized_input_tokens": built["budget"]["serialized_input_tokens"],
        "configured_output_tokens": built["budget"]["configured_output_tokens"],
        "suggested_cumulative_hard_limit": built["budget"][
            "suggested_cumulative_hard_limit"
        ],
        "input_snapshot_sha256": input_sha,
        "execution_plan_sha256": plan_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "output_feasibility_sha256": feasibility_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
        "accounting_adjudication_sha256": built["accounting_adjudication_sha256"],
        "revised_execution_report_sha256": built["revised_execution_report_sha256"],
    }
    report_sha = _write_once(output / "plan_report.json", report)
    return {**report, "plan_report_sha256": report_sha}


def main() -> int:
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
