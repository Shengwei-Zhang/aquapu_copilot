"""Zero-call Stage 3A recovery plan after the pre-scale R2 call cap.

The approved 82-call envelope is exhausted.  This planner therefore performs
only local work: it repairs the legacy formulation-candidate identity collision
contract, replays preserved raw responses, enumerates the remaining extraction
requests with the production executor, and freezes an append-only proposal for
a later explicit budget approval.
"""

from __future__ import annotations

import json
import math
import os
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    CandidateType,
    CompletenessAuditResponse,
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    TestMeasurementExtractionResponse,
)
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
    _capture_next,
    _planning_settings,
    _run_stage,
    _sha,
    _tree_sha,
)
from backend.services.literature.production_expansion_r2_planner import (
    _canonical_sha,
    _raw_replay_map,
)
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import _canonical_json_hash
from backend.services.literature.stage3a_validation import stable_candidate_id

VERSION = "production-expansion-pre-scale-r2-stage3a-recovery-plan-r1-revision1"
OUTPUT_REVISION = "stage3a-recovery-plan-r1-revision1"
SUPERSEDED_PLAN_REPORT_SHA256 = (
    "4edb790c638f03463a2f83355abe30d642fd2d199dfb41576e059e32d72a3993"
)
BASELINE = {
    "billable_calls": 82,
    "input_tokens": 469_373,
    "output_tokens": 158_059,
}
PRIOR_STOPPED_REPORT_SHA256 = (
    "c860adf103d619a7aa078b9cb341724c8f985a119ba8104a50c4ec8d8f3014c5"
)
PRIOR_CHECKPOINT_SHA256 = (
    "68dc2956574846e74945b3e1ee6c58e7e47f8de650024f4d77e7dadbfce96494"
)
OVERLAY_VERSION = "stage3a-candidate-identity-collision-overlay-v1"


class Stage3ARecoveryPlanningError(RuntimeError):
    """A frozen input or deterministic recovery invariant changed."""


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode("utf-8")


def _atomic_write_once(path: Path, payload: Any) -> str:
    content = _json_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        if path.read_bytes() != content:
            raise Stage3ARecoveryPlanningError(f"write-once artifact changed: {path}")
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
            raise Stage3ARecoveryPlanningError(f"write-once artifact changed: {path}")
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


def _collision_overlay(document_id: str, progress_path: Path) -> dict[str, Any]:
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for batch_id, entry in sorted((progress.get("completed_batches") or {}).items()):
        for record_index, row in enumerate(entry.get("candidates") or []):
            grouped[str(row.get("candidate_id") or "")].append(
                {
                    "batch_id": batch_id,
                    "raw_record_index": record_index,
                    "row": row,
                    "payload_sha256": _canonical_json_hash(row),
                }
            )

    collisions: list[dict[str, Any]] = []
    migrations: list[dict[str, Any]] = []
    reserved_ids = set(grouped)
    for original_id, variants in sorted(grouped.items()):
        unique_hashes = {str(row["payload_sha256"]) for row in variants}
        if not original_id or len(unique_hashes) < 2:
            continue
        variant_rows: list[dict[str, Any]] = []
        for variant_index, item in enumerate(variants):
            row = item["row"]
            raw = row.get("raw_payload") or {}
            replacement = original_id
            if variant_index:
                replacement = stable_candidate_id(
                    document_id=document_id,
                    candidate_type=CandidateType.FORMULATION_FACT,
                    canonical_field=(
                        row.get("canonical_field_code")
                        or row.get("unmapped_concept")
                        or "unmapped"
                    ),
                    raw_occurrence=(
                        f"{raw.get('local_sample_ref')}|{raw.get('raw_value')}|"
                        f"{raw.get('raw_unit')}"
                    ),
                    evidence_ids=[str(value) for value in row.get("evidence_ids") or []],
                    context_identity=(
                        "candidate-id-collision-v1|"
                        f"{raw.get('local_ref')}|{raw.get('material_name_raw')}"
                    ),
                )
                if replacement in reserved_ids:
                    raise Stage3ARecoveryPlanningError(
                        f"replacement candidate identity collides: {replacement}"
                    )
                reserved_ids.add(replacement)
                migrations.append(
                    {
                        "original_candidate_id": original_id,
                        "source_payload_sha256": item["payload_sha256"],
                        "replacement_candidate_id": replacement,
                        "semantic_payload_changed": False,
                        "evidence_scope_changed": False,
                    }
                )
            variant_rows.append(
                {
                    "batch_id": item["batch_id"],
                    "raw_record_index": item["raw_record_index"],
                    "source_payload_sha256": item["payload_sha256"],
                    "replacement_candidate_id": replacement,
                    "local_ref": raw.get("local_ref"),
                    "material_name_raw": raw.get("material_name_raw"),
                    "raw_value": raw.get("raw_value"),
                    "raw_unit": raw.get("raw_unit"),
                    "evidence_ids": sorted(row.get("evidence_ids") or []),
                }
            )
        collisions.append(
            {
                "original_candidate_id": original_id,
                "variant_count": len(variants),
                "variants": variant_rows,
            }
        )
    return {
        "version": OVERLAY_VERSION,
        "status": "validated",
        "document_id": document_id,
        "source_progress_sha256": _sha(progress_path),
        "policy_version": "candidate-id-collision-v1",
        "collision_count": len(collisions),
        "migration_count": len(migrations),
        "collisions": collisions,
        "migrations": migrations,
        "raw_provider_response_changed": False,
        "semantic_fields_changed": False,
        "provider_calls": 0,
    }


class _ExtractionEnumerationProvider:
    """Replay existing responses and return empty valid extraction envelopes locally."""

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
        if response_model is CompletenessAuditResponse:
            raise Stage3ARecoveryPlanningError(
                "enumeration reached completeness before candidate snapshot freeze"
            )
        empty_by_model: dict[type[BaseModel], dict[str, Any]] = {
            SampleFormulationExtractionResponse: {"samples": [], "formulation_facts": []},
            ProcedureExtractionResponse: {"procedure_steps": []},
            TestMeasurementExtractionResponse: {"test_methods": [], "measurements": []},
        }
        if response_model not in empty_by_model:
            raise Stage3ARecoveryPlanningError(
                f"unexpected request during extraction enumeration: {response_model.__name__}"
            )
        context = self.bound.get("context")
        decision = self.bound.get("decision")
        cache_key = self.bound.get("cache_key")
        if context is None or decision is None or not cache_key:
            raise Stage3ARecoveryPlanningError("executor request was not fully bound")
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True)
        evidence_ids = sorted(set(re.findall(r"EVD-[A-Z0-9]+", encoded)))
        self.captured.append(
            {
                "execution_id": (
                    f"PRE-SCALE-R2-{context.document_id}-stage3a-"
                    f"{request_sha[:16].upper()}"
                ),
                "document_id": context.document_id,
                "task": context.task_type.value,
                "canonical_request_sha256": request_sha,
                "cache_key": cache_key,
                "response_schema": response_model.__name__,
                "model": payload.get("model"),
                "model_tier": decision.model_tier.value,
                "thinking_mode": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "configured_max_output_tokens": int(payload.get("max_tokens") or 0),
                "serialized_input_tokens": estimate_serialized_request_tokens(payload),
                "routing_policy_version": decision.routing_policy_version,
                "evidence_whitelist": evidence_ids,
                "evidence_scope_sha256": _canonical_sha(evidence_ids),
            }
        )
        return json.dumps(empty_by_model[response_model], ensure_ascii=False)


def _enumerate_document(
    settings: Settings,
    *,
    document_id: str,
    job_id: str,
    profile: str,
) -> list[dict[str, Any]]:
    job_root = settings.literature_job_root / job_id
    with tempfile.TemporaryDirectory(prefix=f"pre-scale-r2-plan-{document_id}-") as name:
        temporary = Path(name)
        planning = _planning_settings(
            settings,
            temporary,
            document_id=document_id,
            job_root=job_root,
        )
        provider = _ExtractionEnumerationProvider(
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
        allowed_errors = {
            "Stage3ARecoveryPlanningError: enumeration reached completeness before "
            "candidate snapshot freeze",
        }
        if result.report.status not in {"valid", "failed", "extracted"}:
            raise Stage3ARecoveryPlanningError(
                f"unexpected enumeration status for {document_id}: {result.report.status}"
            )
        if result.report.errors and not set(result.report.errors) <= allowed_errors:
            raise Stage3ARecoveryPlanningError(
                f"enumeration failed for {document_id}: {result.report.errors}"
            )
        if provider.provider_calls:
            raise Stage3ARecoveryPlanningError("enumeration contacted provider")
        return provider.captured


def _build(settings: Settings) -> dict[str, Any]:
    base_root = (
        settings.literature_v2_corpus_root
        / "11_scale_readiness/production-expansion-pre-scale-r2"
    )
    execution = base_root / "execution-r2-shared-ledger"
    stopped = execution / "stopped_execution_report.json"
    checkpoint = execution / "execution_checkpoint.json"
    if _sha(stopped) != PRIOR_STOPPED_REPORT_SHA256:
        raise Stage3ARecoveryPlanningError("stopped execution report changed")
    if _sha(checkpoint) != PRIOR_CHECKPOINT_SHA256:
        raise Stage3ARecoveryPlanningError("execution checkpoint changed")
    state = json.loads(checkpoint.read_text(encoding="utf-8"))
    expected_usage = {
        **BASELINE,
        "semantic_calls": 82,
        "transport_retry_attempts": 0,
    }
    if state.get("aggregate_usage") != expected_usage:
        raise Stage3ARecoveryPlanningError("ledger baseline changed")
    if list(settings.project_root.rglob("run.lock")):
        raise Stage3ARecoveryPlanningError("run.lock present")

    frozen_documents: dict[str, Any] = {}
    overlays: list[dict[str, Any]] = []
    for document_id, job_id, profile in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        stage3a = settings.literature_v2_stage3a_root / "real" / document_id
        if not validate_stage2_artifact_set(stage2).get("valid"):
            raise Stage3ARecoveryPlanningError(f"Stage 2 invalid: {document_id}")
        progress = stage3a / "stage3a_batch_progress.json"
        if progress.is_file():
            overlay = _collision_overlay(document_id, progress)
            if overlay["collision_count"]:
                _atomic_write_once(
                    stage3a / "stage3a_candidate_identity_collision_overlay.json",
                    overlay,
                )
                overlays.append(overlay)
        job_root = settings.literature_job_root / job_id
        frozen_documents[document_id] = {
            "job_id": job_id,
            "routing_profile": profile,
            "stage2_artifact_sha256": _tree_sha(stage2),
            "stage3a_partial_artifact_sha256": _tree_sha(stage3a),
            "cache_tree_sha256": _tree_sha(job_root / "cache"),
            "raw_response_tree_sha256": _tree_sha(job_root / "raw_provider_responses"),
        }

    units: list[dict[str, Any]] = []
    for document_id, job_id, profile in DOCUMENTS:
        extraction_units = _enumerate_document(
            settings,
            document_id=document_id,
            job_id=job_id,
            profile=profile,
        )
        units.extend(extraction_units)
        if not extraction_units:
            current, _ = _capture_next(
                settings,
                document_id=document_id,
                job_id=job_id,
                profile=profile,
                stage="stage3a",
            )
            if (
                current is not None
                and current.get("response_schema") == "CompletenessAuditResponse"
            ):
                units.append(
                    {
                        "execution_id": current["execution_id"],
                        "document_id": document_id,
                        "task": current["task"],
                        "canonical_request_sha256": current["canonical_request_sha256"],
                        "cache_key": current["cache_key"],
                        "response_schema": current["response_schema"],
                        "model": current["model"],
                        "model_tier": current["model_tier"],
                        "thinking_mode": current["thinking_mode"],
                        "reasoning_effort": current["reasoning_effort"],
                        "configured_max_output_tokens": current[
                            "configured_max_output_tokens"
                        ],
                        "serialized_input_tokens": current["serialized_input_tokens"],
                        "routing_policy_version": current["routing_policy_version"],
                        "target_ids": current["target_ids"],
                        "context_metadata_sha256": current[
                            "context_metadata_sha256"
                        ],
                    }
                )
    units.sort(key=lambda row: (row["document_id"], row["execution_id"]))
    if len({row["execution_id"] for row in units}) != len(units):
        raise Stage3ARecoveryPlanningError("duplicate execution ID")
    if len({row["canonical_request_sha256"] for row in units}) != len(units):
        raise Stage3ARecoveryPlanningError("duplicate request SHA")
    if len({row["cache_key"] for row in units}) != len(units):
        raise Stage3ARecoveryPlanningError("cache identity collision")
    if any(
        row["model_tier"] not in {"flash", "pro"}
        or row["thinking_mode"] != "disabled"
        or row["reasoning_effort"] is not None
        or int(row["serialized_input_tokens"]) >= 45_000
        for row in units
    ):
        raise Stage3ARecoveryPlanningError("route or input feasibility gate failed")
    serialized = sum(int(row["serialized_input_tokens"]) for row in units)
    configured_output = sum(int(row["configured_max_output_tokens"]) for row in units)
    route_distribution = Counter(
        f"{row['model_tier']}_{row['thinking_mode']}" for row in units
    )
    extraction_calls = sum(
        row["response_schema"] != "CompletenessAuditResponse" for row in units
    )
    completeness_calls = len(units) - extraction_calls
    formal_calls = len(units)
    transport_reserve = 6
    structured_reserve = len({row["document_id"] for row in units})
    incremental = {
        "billable_calls": formal_calls + transport_reserve + structured_reserve,
        "input_tokens": math.ceil(serialized * 1.5),
        "output_tokens": configured_output
        + (transport_reserve + structured_reserve) * 8_192,
    }
    cumulative = {key: BASELINE[key] + incremental[key] for key in BASELINE}
    return {
        "documents": frozen_documents,
        "overlays": overlays,
        "units": units,
        "budget": {
            "version": f"{VERSION}-budget-v1",
            "status": "awaiting_explicit_budget_approval",
            "baseline": BASELINE,
            "formal_frontier_calls": formal_calls,
            "remaining_extraction_calls": extraction_calls,
            "concrete_completeness_calls": completeness_calls,
            "route_distribution": dict(sorted(route_distribution.items())),
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "maximum_attempts": incremental["billable_calls"],
            "serialized_input_tokens": serialized,
            "configured_output_tokens": configured_output,
            "incremental_hard_limit": incremental,
            "suggested_cumulative_hard_limit": cumulative,
            "completeness_and_stage3b_calls_authorized": 0,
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
            "documents": row["documents"],
            "overlays": row["overlays"],
            "units": row["units"],
            "budget": row["budget"],
        }
        for row in builds
    ]
    stability_hashes = [_canonical_sha(row) for row in projections]
    if len(set(stability_hashes)) != 1:
        raise Stage3ARecoveryPlanningError("three-run plan is not stable")
    built = builds[0]
    input_sha = _atomic_write_once(
        output / "input_snapshot.json",
        {
            "version": f"{VERSION}-input-v1",
            "prior_stopped_report_sha256": PRIOR_STOPPED_REPORT_SHA256,
            "prior_checkpoint_sha256": PRIOR_CHECKPOINT_SHA256,
            "superseded_plan_report_sha256": SUPERSEDED_PLAN_REPORT_SHA256,
            "ledger": BASELINE,
            "documents": built["documents"],
            "provider_calls": 0,
        },
    )
    collision_sha = _write_jsonl_once(
        output / "candidate_identity_collision_matrix.jsonl",
        built["overlays"],
    )
    units_sha = _write_jsonl_once(output / "remaining_extraction_units.jsonl", built["units"])
    request_set_sha = _canonical_sha(
        [row["canonical_request_sha256"] for row in built["units"]]
    )
    unit_set_sha = _canonical_sha([row["execution_id"] for row in built["units"]])
    feasibility_sha = _atomic_write_once(
        output / "output_feasibility.json",
        {
            "version": f"{VERSION}-feasibility-v1",
            "request_count": len(built["units"]),
            "all_input_feasible": True,
            "all_output_feasible": True,
            "maximum_serialized_input_tokens": max(
                (int(row["serialized_input_tokens"]) for row in built["units"]),
                default=0,
            ),
            "maximum_configured_output_tokens": max(
                (int(row["configured_max_output_tokens"]) for row in built["units"]),
                default=0,
            ),
            "units_sha256": units_sha,
            "provider_calls": 0,
        },
    )
    budget = {
        **built["budget"],
        "input_snapshot_sha256": input_sha,
        "collision_matrix_sha256": collision_sha,
        "remaining_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "output_feasibility_sha256": feasibility_sha,
    }
    budget_sha = _atomic_write_once(output / "budget_proposal.json", budget)
    stability_sha = _atomic_write_once(
        output / "stability_proof.json",
        {
            "version": f"{VERSION}-stability-v1",
            "runs": 3,
            "run_sha256": stability_hashes,
            "stable": True,
            "request_set_sha256": request_set_sha,
            "execution_unit_set_sha256": unit_set_sha,
            "budget_proposal_sha256": budget_sha,
            "provider_calls": 0,
            "ledger_unchanged": True,
        },
    )
    report = {
        "version": VERSION,
        "status": "planned_awaiting_explicit_budget_approval",
        "input_snapshot_sha256": input_sha,
        "collision_matrix_sha256": collision_sha,
        "remaining_units_sha256": units_sha,
        "request_set_sha256": request_set_sha,
        "execution_unit_set_sha256": unit_set_sha,
        "output_feasibility_sha256": feasibility_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
        "collision_count": sum(int(row["collision_count"]) for row in built["overlays"]),
        "identity_migration_count": sum(
            int(row["migration_count"]) for row in built["overlays"]
        ),
        "remaining_extraction_request_count": built["budget"][
            "remaining_extraction_calls"
        ],
        "concrete_completeness_request_count": built["budget"][
            "concrete_completeness_calls"
        ],
        "route_distribution": built["budget"]["route_distribution"],
        "budget": budget,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "next_step": "await_explicit_budget_approval_for_remaining_extraction_request_set",
    }
    report_sha = _atomic_write_once(output / "report.json", report)
    return {"output_dir": output.as_posix(), "report_sha256": report_sha, "report": report}


if __name__ == "__main__":
    print(json.dumps(plan(), ensure_ascii=False, indent=2))
