"""Zero-call output-exhaustion remediation plan for pre-scale Stage 4B-1."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature import (
    production_expansion_pre_scale_r2_stage4b1_review_r1 as stage4b1,
)
from backend.services.literature import (
    production_expansion_r2_stage4b1_review_r1 as implementation,
)
from backend.services.literature.production_expansion_pre_scale_r2_stage4a_r1 import (
    DOCUMENTS,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)

VERSION = "production-expansion-pre-scale-r2-stage4b1-output-remediation-r2"
PROMPT_VERSION = "production-expansion-pre-scale-r2-high-impact-review-output-safe-v2"
SCHEMA_VERSION = "production-expansion-pre-scale-r2-high-impact-review-schema-v1"
VALIDATOR_VERSION = "production-expansion-pre-scale-r2-high-impact-review-validator-v1"
OUTPUT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-pre-scale-r2-stage4b1-output-remediation-r2"
)
PRIOR_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-pre-scale-r2-stage4b1-high-impact-review-r1"
)
BASELINE = {
    "billable_calls": 165,
    "input_tokens": 1_326_305,
    "output_tokens": 279_862,
}
PROPOSED_HARD_LIMITS = {
    "billable_calls": 169,
    "input_tokens": 1_400_000,
    "output_tokens": 310_000,
}
EXPECTED_PRIOR_HASHES = {
    "llm_review_request_plan.json": (
        "1ae3054000e5ed94323d2a8d3dae608191244ca6ecba787498a545d5609c4673"
    ),
    "execution_checkpoint.json": (
        "36571bcdd3ac0f1e4f16814ad32b80ca1098c05d0d65f2f5c689ab193f2d1262"
    ),
    "llm_review_report.json": (
        "84c3527aea130bd7f483be7f65026957e0309b9b777c064e63a130584be2f8f4"
    ),
    "artifact_manifest.json": (
        "c56ef7d4a0a047de6c5c45af0651f09eb07ddad2f634d89a81a1278b9fe75e0e"
    ),
    "resume_proof.json": (
        "880ed07c30c1ecd9b31eeb0e0e812dd6df5de970a815f5510fd550f2c6b9f042"
    ),
}
EXPECTED_PRIOR_REQUEST_SET = (
    "1e6936d35e419aae492df52fc843a8d1651e316b72bae9349930f38582193062"
)
MAX_OUTPUT_TOKENS = 6000
MAX_INPUT_PER_REQUEST = 45_000
MAX_WORST_JSON = 6_000
APPROVED_PROPOSAL_SHA256 = (
    "96870894f337f53a185539a28475f787de671e50dc45f399d7919f47808aa38c"
)
APPROVED_REQUEST_SET_SHA256 = (
    "614bf842fd2f8255d601ffc607b0b99edff6df00004b24bc886d87fb1275bf7a"
)
MAX_TRANSPORT_RETRIES = 2


class OutputRemediationError(RuntimeError):
    """The prior failure or a frozen recovery identity changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise OutputRemediationError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _write_once(path: Path, payload: Any) -> None:
    implementation._write_once(path, payload)  # noqa: SLF001


def _paths(settings: Settings) -> dict[str, Path]:
    root = settings.project_root
    return {
        "prior": root / PRIOR_REL,
        "output": root / OUTPUT_REL,
        "ledger": root
        / "data/real_data/literature/11_scale_readiness/production-expansion-pre-scale-r2/"
        "stage3b-execution-r1/stage3b_aggregate_ledger.json",
    }


def _freeze_inputs(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    stage4b1._configure()  # noqa: SLF001
    old_paths = stage4b1._paths(settings)  # noqa: SLF001
    frozen_upstream = stage4b1._verify_inputs(  # noqa: SLF001
        settings, old_paths, allow_checkpoint_ledger_growth=True
    )
    prior_hashes = {
        name: _sha(paths["prior"] / name) for name in EXPECTED_PRIOR_HASHES
    }
    if prior_hashes != EXPECTED_PRIOR_HASHES:
        raise OutputRemediationError(f"prior Stage4B-1 artifacts changed: {prior_hashes}")
    ledger = _json(paths["ledger"]).get("cumulative_usage")
    if ledger != BASELINE:
        raise OutputRemediationError(f"ledger changed: {ledger}")
    proposal = _json(paths["prior"] / "llm_review_request_plan.json")
    if proposal.get("request_set_sha256") != EXPECTED_PRIOR_REQUEST_SET:
        raise OutputRemediationError("prior request set changed")
    checkpoint = _json(paths["prior"] / "execution_checkpoint.json")
    if checkpoint.get("completed_batches") != {} or len(
        checkpoint.get("failed_batches") or {}
    ) != 2:
        raise OutputRemediationError("prior terminal batch matrix changed")
    diagnosis: list[dict[str, Any]] = []
    for batch in proposal["batches"]:
        failure = checkpoint["failed_batches"].get(batch["batch_id"])
        if failure is None:
            raise OutputRemediationError(f"missing failure: {batch['batch_id']}")
        error = str(failure.get("error") or "")
        if not (
            failure.get("error_type") == "EmptyCompletionError"
            and "class=output_exhausted" in error
            and "finish_reason='length'" in error
        ):
            raise OutputRemediationError(f"failure is not output exhaustion: {batch['batch_id']}")
        reasoning_len = int(error.split("reasoning_len=")[1].split(")")[0])
        diagnosis.append(
            {
                "batch_id": batch["batch_id"],
                "document_id": batch["document_id"],
                "prior_request_sha256": batch["canonical_request_sha256"],
                "prior_cache_key": batch["cache_key"],
                "prior_route": "pro/medium",
                "finish_reason": "length",
                "final_content_length": 0,
                "reasoning_length": reasoning_len,
                "billed_output_tokens": 6000,
                "raw_final_capture_present": False,
                "reasoning_used_as_answer": False,
                "same_configuration_retry_forbidden": True,
            }
        )
    return {
        "version": f"{VERSION}-input-freeze-v1",
        "status": "valid",
        "prior_artifact_hashes": prior_hashes,
        "prior_request_set_sha256": EXPECTED_PRIOR_REQUEST_SET,
        "prior_input_freeze_sha256": frozen_upstream["input_freeze_sha256"],
        "ledger": BASELINE,
        "ledger_sha256": _sha(paths["ledger"]),
        "diagnosis": diagnosis,
        "provider_calls_added": 0,
        "run_lock": False,
    }


SYSTEM_PROMPT = """You are an evidence-bound literature review assistant.
Return only one compact JSON object matching the supplied response schema. Do not output
analysis, chain-of-thought, Markdown, commentary, or prose outside JSON. Use only candidate,
target and evidence IDs supplied in the current decision. Never create entities, values,
units, fields, evidence, or cross-document links. If evidence is insufficient, return
keep_unresolved or request_manual_table_evidence. Return every decision exactly once."""


def _messages(targets: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "version": VERSION,
                    "decisions": targets,
                    "allowed_decisions": sorted(implementation.ALLOWED_DECISIONS),
                    "human_columns_immutable": True,
                    "formal_package_immutable": True,
                    "response_mode": "schema_json_only",
                },
                ensure_ascii=False,
                sort_keys=True,
            ),
        },
    ]


def _context(document_id: str, batch_id: str, estimate: int) -> TaskContext:
    return TaskContext(
        task_type=TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
        complexity=TaskComplexity.COMPLEX,
        document_id=document_id,
        input_token_estimate=max(500, estimate),
        has_ambiguous_fields=True,
        has_cross_table_context=True,
        risk_level=RiskLevel.HIGH,
        metadata={
            "batch_id": batch_id,
            "review_version": VERSION,
            "explicit_thinking_mode": "disabled",
            "max_output_tokens_override": MAX_OUTPUT_TOKENS,
            "strict_no_recovery": True,
            "recovery_branch": "stage4b1_output_exhaustion_thinking_disabled",
        },
    )


def _build_plan(
    settings: Settings, frozen: dict[str, Any], targets: list[dict[str, Any]]
) -> dict[str, Any]:
    paths = _paths(settings)
    planner_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 0,
            "deepseek_repair_retries": 0,
            "deepseek_routing_cache_dir": paths["output"] / "cache",
            "deepseek_routing_usage_path": paths["output"] / "routing/routing_usage.csv",
        }
    )
    executor = create_routed_executor(planner_settings, provider=MockLLMClient())
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        grouped[str(target["pack_id"])].append(target)
    batches: list[dict[str, Any]] = []
    for sequence, pack_id in enumerate(sorted(grouped), start=1):
        batch_targets = grouped[pack_id]
        document_id = str(batch_targets[0]["document_id"])
        batch_id = f"PRE-SCALE-R2-S4B1-REC-{sequence:03d}-{pack_id}"
        messages = _messages(batch_targets)
        context = _context(
            document_id,
            batch_id,
            sum(len(row["content"]) for row in messages) // 3,
        )
        decision = executor.router.route(context)
        request = build_provider_request(
            decision, _with_response_schema(messages, implementation.ReviewBatch)
        )
        cache_key = executor.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
        )
        batches.append(
            {
                "batch_id": batch_id,
                "document_id": document_id,
                "pack_id": pack_id,
                "decision_ids": [row["decision_id"] for row in batch_targets],
                "targets": batch_targets,
                "messages": messages,
                "model_tier": decision.model_tier.value,
                "thinking": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "max_output_tokens": decision.max_output_tokens,
                "canonical_request_sha256": canonical_request_payload_hash(request),
                "cache_key": cache_key,
                "serialized_input_tokens": estimate_serialized_request_tokens(request),
                "worst_case_json_tokens": 250 + 500 * len(batch_targets),
            }
        )
    input_tokens = sum(int(row["serialized_input_tokens"]) for row in batches)
    output_tokens = sum(int(row["worst_case_json_tokens"]) for row in batches)
    request_rows = [
        {
            "batch_id": row["batch_id"],
            "request_sha256": row["canonical_request_sha256"],
            "cache_key": row["cache_key"],
        }
        for row in batches
    ]
    gates = {
        "batch_count_exact_2": len(batches) == 2,
        "targets_exact_8": sum(len(row["decision_ids"]) for row in batches) == 8,
        "pro_thinking_disabled": all(
            row["model_tier"] == "pro" and row["thinking"] == "disabled"
            for row in batches
        ),
        "input_per_request_lt_45000": all(
            row["serialized_input_tokens"] < MAX_INPUT_PER_REQUEST for row in batches
        ),
        "worst_json_le_6000": all(
            row["worst_case_json_tokens"] <= MAX_WORST_JSON for row in batches
        ),
        "request_sha_unique": len({row["request_sha256"] for row in request_rows})
        == len(request_rows),
        "cache_key_unique": len({row["cache_key"] for row in request_rows})
        == len(request_rows),
        "prior_request_sha_not_reused": not any(
            row["request_sha256"]
            in {
                item["prior_request_sha256"] for item in frozen["diagnosis"]
            }
            for row in request_rows
        ),
        "same_wave_dependency_zero": True,
    }
    return {
        "version": VERSION,
        "status": "awaiting_explicit_execution_approval",
        "input_freeze_sha256": canonical_request_payload_hash(frozen),
        "batches": batches,
        "request_set_sha256": canonical_request_payload_hash(request_rows),
        "execution_unit_set_sha256": canonical_request_payload_hash(
            [row["batch_id"] for row in batches]
        ),
        "route_distribution": dict(
            Counter(f"{row['model_tier']}/{row['thinking']}" for row in batches)
        ),
        "exact_serialized_input_tokens": input_tokens,
        "worst_case_json_tokens": output_tokens,
        "budget": {
            "baseline": BASELINE,
            "proposed_hard_limits": PROPOSED_HARD_LIMITS,
            "formal_requests": 2,
            "transport_retry_reserve": 2,
            "structured_repair_reserve": 0,
            "projected_input_with_1_35": BASELINE["input_tokens"]
            + ceil(input_tokens * 1.35),
            "projected_output_with_1_5": BASELINE["output_tokens"]
            + ceil(output_tokens * 1.5),
        },
        "gates": gates,
        "all_execution_gates_passed": all(gates.values()),
        "provider_calls_added": 0,
    }


def plan(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _freeze_inputs(settings, paths)
    targets = cast(
        list[dict[str, Any]],
        json.loads((paths["prior"] / "llm_review_targets.json").read_text()),
    )
    if len(targets) != 8:
        raise OutputRemediationError("provider target set changed")
    runs = [_build_plan(settings, frozen, targets) for _ in range(3)]
    run_hashes = [canonical_request_payload_hash(row) for row in runs]
    if len(set(run_hashes)) != 1:
        raise OutputRemediationError("three remediation plans are not stable")
    proposal = runs[0]
    _write_once(paths["output"] / "output_exhaustion_diagnosis.json", frozen)
    _write_once(paths["output"] / "output_remediation_execution_proposal.json", proposal)
    proof = {
        "version": f"{VERSION}-stability-proof-v1",
        "stable": True,
        "run_sha256": run_hashes,
        "request_set_sha256": [row["request_set_sha256"] for row in runs],
        "execution_unit_set_sha256": [
            row["execution_unit_set_sha256"] for row in runs
        ],
        "ledger_sha256": _sha(paths["ledger"]),
        "prior_stage4b1_unchanged": True,
        "provider_calls_added": 0,
    }
    _write_once(paths["output"] / "output_remediation_stability_proof.json", proof)
    return {
        "status": proposal["status"],
        "proposal_sha256": _sha(
            paths["output"] / "output_remediation_execution_proposal.json"
        ),
        "request_set_sha256": proposal["request_set_sha256"],
        "execution_unit_set_sha256": proposal["execution_unit_set_sha256"],
        "route_distribution": proposal["route_distribution"],
        "exact_serialized_input_tokens": proposal["exact_serialized_input_tokens"],
        "worst_case_json_tokens": proposal["worst_case_json_tokens"],
        "all_execution_gates_passed": proposal["all_execution_gates_passed"],
        "stability_proof_sha256": _sha(
            paths["output"] / "output_remediation_stability_proof.json"
        ),
        "provider_calls_added": 0,
    }


def _verify_execution_identity(paths: dict[str, Path]) -> dict[str, Any]:
    proposal_path = paths["output"] / "output_remediation_execution_proposal.json"
    if _sha(proposal_path) != APPROVED_PROPOSAL_SHA256:
        raise OutputRemediationError("approved proposal SHA changed")
    proposal = _json(proposal_path)
    if proposal.get("request_set_sha256") != APPROVED_REQUEST_SET_SHA256:
        raise OutputRemediationError("approved request-set SHA changed")
    if not proposal.get("all_execution_gates_passed"):
        raise OutputRemediationError("approved execution gates no longer pass")
    if len(proposal.get("batches") or []) != 2:
        raise OutputRemediationError("approved execution unit count changed")
    return proposal


def _verify_nonledger_lineage(paths: dict[str, Path]) -> None:
    prior_hashes = {
        name: _sha(paths["prior"] / name) for name in EXPECTED_PRIOR_HASHES
    }
    if prior_hashes != EXPECTED_PRIOR_HASHES:
        raise OutputRemediationError("prior Stage4B-1 lineage changed")
    if (paths["output"] / "run.lock").exists():
        raise OutputRemediationError("remediation run.lock exists")


def _update_ledger(path: Path, delta: dict[str, int]) -> dict[str, int]:
    payload = _json(path)
    current = cast(dict[str, int], payload["cumulative_usage"])
    updated = {
        key: int(current[key]) + int(delta[key])
        for key in ("billable_calls", "input_tokens", "output_tokens")
    }
    if any(updated[key] > PROPOSED_HARD_LIMITS[key] for key in updated):
        raise OutputRemediationError("approved cumulative budget exceeded")
    payload["cumulative_usage"] = updated
    implementation._write_json(path, payload)  # noqa: SLF001
    return updated


def _checkpoint_default(proposal_sha256: str) -> dict[str, Any]:
    return {
        "version": VERSION,
        "proposal_sha256": proposal_sha256,
        "request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "completed_batches": {},
        "failed_batches": {},
        "suggestions": {},
        "provider_attempts": 0,
        "transport_retry_count": 0,
        "structured_repair_count": 0,
        "cache_hits": 0,
        "ledger_after": BASELINE,
    }


def execute(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    checkpoint_path = paths["output"] / "execution_checkpoint.json"
    if checkpoint_path.is_file() and _json(checkpoint_path).get("completed") is True:
        report_path = paths["output"] / "llm_review_report.json"
        if report_path.is_file():
            return {
                **_json(report_path),
                "resumed": True,
                "resume_provider_calls_added": 0,
            }
        return finalize(project_root)

    plan(project_root)
    proposal = _verify_execution_identity(paths)
    frozen = _freeze_inputs(settings, paths)
    if canonical_request_payload_hash(frozen) != proposal["input_freeze_sha256"]:
        raise OutputRemediationError("frozen input changed before provider execution")
    approval = {
        "version": f"{VERSION}-execution-approval-v1",
        "proposal_sha256": APPROVED_PROPOSAL_SHA256,
        "request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "baseline": BASELINE,
        "hard_limits": PROPOSED_HARD_LIMITS,
        "formal_requests": 2,
        "transport_retry_reserve": MAX_TRANSPORT_RETRIES,
        "structured_repair_reserve": 0,
        "route": "DeepSeek Pro / thinking disabled",
        "frozen_local_review_evidence_authorized": True,
        "formal_package_mutation_authorized": False,
        "human_column_mutation_authorized": False,
    }
    _write_once(paths["output"] / "stage4b1_r2_execution_approval.json", approval)
    checkpoint = (
        _json(checkpoint_path)
        if checkpoint_path.is_file()
        else _checkpoint_default(APPROVED_PROPOSAL_SHA256)
    )
    current = cast(dict[str, int], _json(paths["ledger"])["cumulative_usage"])
    if current != checkpoint["ledger_after"]:
        raise OutputRemediationError("ledger changed outside remediation checkpoint")

    targets = {
        str(target["decision_id"]): target
        for batch in proposal["batches"]
        for target in batch["targets"]
    }
    run_lock = paths["output"] / "run.lock"
    implementation._write_json(  # noqa: SLF001
        run_lock, {"pid": os.getpid(), "version": VERSION}
    )
    runtime_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 1,
            "deepseek_repair_retries": 0,
            "deepseek_routing_cache_dir": paths["output"] / "cache",
            "deepseek_routing_usage_path": paths["output"] / "routing/routing_usage.csv",
        }
    )
    deepseek = DeepSeekClient(runtime_settings, MockLLMClient())
    raw = RawCapturingRoutedProvider(
        deepseek,
        capture_root=paths["output"] / "raw_provider_responses",
        forbidden_secrets=(runtime_settings.deepseek_api_key or "",),
    )
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=(
                PROPOSED_HARD_LIMITS["billable_calls"] - current["billable_calls"]
            ),
            max_input_tokens=(
                PROPOSED_HARD_LIMITS["input_tokens"] - current["input_tokens"]
            ),
            max_output_tokens=(
                PROPOSED_HARD_LIMITS["output_tokens"] - current["output_tokens"]
            ),
        ),
    )
    executor = create_routed_executor(runtime_settings, provider=budgeted)
    last_snapshot = budgeted.snapshot()
    try:
        for batch in proposal["batches"]:
            batch_id = str(batch["batch_id"])
            if (
                batch_id in checkpoint["completed_batches"]
                or batch_id in checkpoint["failed_batches"]
            ):
                continue
            context = _context(
                str(batch["document_id"]),
                batch_id,
                int(batch["serialized_input_tokens"]),
            )
            decision = executor.router.route(context)
            request = build_provider_request(
                decision,
                _with_response_schema(batch["messages"], implementation.ReviewBatch),
            )
            if canonical_request_payload_hash(request) != batch["canonical_request_sha256"]:
                raise OutputRemediationError(f"request hash changed: {batch_id}")
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=batch["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            if cache_key != batch["cache_key"]:
                raise OutputRemediationError(f"cache key changed: {batch_id}")
            raw.bind(
                RawCaptureContext(
                    document_id=str(batch["document_id"]),
                    execution_unit_id=batch_id,
                    attempt_id=f"{batch_id}-attempt-1",
                    canonical_request_sha256=str(batch["canonical_request_sha256"]),
                    cache_key=cache_key,
                    provider="deepseek",
                    model=str(decision.model_name),
                    route={
                        "task_type": (
                            TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value
                        ),
                        "model_tier": decision.model_tier.value,
                    },
                    thinking={
                        "mode": decision.thinking_mode.value,
                        "reasoning_effort": decision.reasoning_effort,
                    },
                )
            )
            try:
                result = executor.execute(
                    context=context,
                    messages=batch["messages"],
                    response_model=implementation.ReviewBatch,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                )
                parsed = (
                    result.parsed_result
                    if isinstance(result.parsed_result, implementation.ReviewBatch)
                    else implementation.ReviewBatch.model_validate(result.parsed_result)
                )
                returned = [row.decision_id for row in parsed.items]
                if len(returned) != len(set(returned)) or set(returned) != set(
                    batch["decision_ids"]
                ):
                    raise ValueError("decision coverage mismatch")
                validated = [
                    implementation._validate_suggestion(  # noqa: SLF001
                        row, targets[row.decision_id]
                    )
                    for row in parsed.items
                ]
                for suggestion in validated:
                    checkpoint["suggestions"][suggestion["decision_id"]] = suggestion
                checkpoint["completed_batches"][batch_id] = {
                    "decision_ids": batch["decision_ids"],
                    "route": f"{decision.model_tier.value}/{decision.reasoning_effort}",
                    "cache_hit": result.cache_hit,
                    "raw_capture": raw.last_capture,
                    "result_sha256": canonical_request_payload_hash(validated),
                }
                checkpoint["cache_hits"] += int(result.cache_hit)
            except Exception as exc:  # noqa: BLE001
                for decision_id in batch["decision_ids"]:
                    checkpoint["suggestions"][decision_id] = implementation._deferred(  # noqa: SLF001
                        targets[decision_id], f"{type(exc).__name__}: {exc}"
                    )
                checkpoint["failed_batches"][batch_id] = {
                    "decision_ids": batch["decision_ids"],
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1200],
                    "raw_capture": raw.last_capture,
                }
            snapshot = budgeted.snapshot()
            delta = {
                key: int(snapshot[key]) - int(last_snapshot[key])
                for key in ("billable_calls", "input_tokens", "output_tokens")
            }
            metrics = budgeted.last_call_metrics
            checkpoint["transport_retry_count"] += (
                int(metrics.retry_count or 0) if metrics else 0
            )
            if checkpoint["transport_retry_count"] > MAX_TRANSPORT_RETRIES:
                raise OutputRemediationError("transport retry reserve exceeded")
            checkpoint["provider_attempts"] += delta["billable_calls"]
            checkpoint["ledger_after"] = _update_ledger(paths["ledger"], delta)
            checkpoint["last_batch_id"] = batch_id
            implementation._write_json(checkpoint_path, checkpoint)  # noqa: SLF001
            last_snapshot = snapshot
        checkpoint["completed"] = True
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        implementation._write_json(checkpoint_path, checkpoint)  # noqa: SLF001
    finally:
        run_lock.unlink(missing_ok=True)
    return finalize(project_root)


def finalize(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    _verify_nonledger_lineage(paths)
    proposal = _verify_execution_identity(paths)
    checkpoint = _json(paths["output"] / "execution_checkpoint.json")
    ledger = cast(dict[str, int], _json(paths["ledger"])["cumulative_usage"])
    if ledger != checkpoint.get("ledger_after"):
        raise OutputRemediationError("ledger does not match remediation checkpoint")

    prior_suggestions = _jsonl(paths["prior"] / "llm_review_suggestions.jsonl")
    replaced_ids = set(checkpoint["suggestions"])
    suggestions = [
        checkpoint["suggestions"].get(row["decision_id"], row)
        for row in prior_suggestions
    ]
    if replaced_ids != {
        row["decision_id"] for row in suggestions if row["decision_id"] in replaced_ids
    }:
        raise OutputRemediationError("recovery decision set is not a subset of prior output")
    suggestions.sort(key=lambda row: (row["document_id"], row["decision_id"]))
    issues = [
        {
            "document_id": row["document_id"],
            "decision_id": row["decision_id"],
            "candidate_id": row["candidate_id"],
            "llm_status": row["llm_status"],
            "errors": row["python_validation_errors"],
        }
        for row in suggestions
        if row["llm_status"] != "llm_validated_provisional"
    ]
    matrix = _jsonl(paths["prior"] / "high_impact_decision_matrix.jsonl")
    matrix_by_decision = {str(row["decision_id"]): row for row in matrix}
    projection = {
        "version": f"{VERSION}-unlock-projection-v1",
        "potential_measurement_count": len(matrix),
        "provider_review_target_count": len(replaced_ids),
        "deterministic_defer_count": len(matrix) - len(replaced_ids),
        "provisional_unlock_upper_bound": sum(
            int(matrix_by_decision[row["decision_id"]]["downstream_impacted_measurement_count"])
            for row in suggestions
            if row["llm_status"] == "llm_validated_provisional"
        ),
        "formal_entities_created": 0,
        "human_confirmation_required": True,
    }
    implementation._write_jsonl(  # noqa: SLF001
        paths["output"] / "llm_review_suggestions.jsonl", suggestions
    )
    implementation._write_jsonl(  # noqa: SLF001
        paths["output"] / "llm_review_issues.jsonl", issues
    )
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "dependency_unlock_projection.json", projection
    )
    status_counts = Counter(row["llm_status"] for row in suggestions)
    decision_counts = Counter(row["llm_suggested_decision"] for row in suggestions)
    report = {
        "version": VERSION,
        "status": "suggestions_complete_awaiting_human_review",
        "proposal_sha256": APPROVED_PROPOSAL_SHA256,
        "request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "provider_target_count": len(replaced_ids),
        "provider_batch_count": len(checkpoint["completed_batches"])
        + len(checkpoint["failed_batches"]),
        "successful_batches": len(checkpoint["completed_batches"]),
        "failed_batches": len(checkpoint["failed_batches"]),
        "suggested_decision_counts": dict(decision_counts),
        "validator_status_counts": dict(status_counts),
        "cache_hits": checkpoint["cache_hits"],
        "transport_retry_count": checkpoint["transport_retry_count"],
        "structured_repair_count": 0,
        "usage_added": {key: ledger[key] - BASELINE[key] for key in BASELINE},
        "ledger_final": ledger,
        "provider_mock_fallback_ocr_added": [
            ledger["billable_calls"] - BASELINE["billable_calls"],
            0,
            0,
            0,
        ],
        "formal_package_mutated": False,
        "human_columns_mutated": False,
        "reasoning_content_used_as_answer": False,
        "raw_capture_coverage": {
            "captured_batches": sum(
                bool(row.get("raw_capture"))
                for row in checkpoint["completed_batches"].values()
            ),
            "successful_batches": len(checkpoint["completed_batches"]),
        },
        "dependency_unlock_projection": projection,
    }
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "llm_review_report.json", report
    )

    prior_payload = _json(paths["prior"] / "workbook_suggestion_payload.json")
    suggestion_by_decision = {row["decision_id"]: row for row in suggestions}
    evidence_by_decision = {
        str(target["decision_id"]): {
            str(evidence["evidence_id"]): evidence
            for evidence in target.get("evidence_whitelist") or []
        }
        for batch in proposal["batches"]
        for target in batch["targets"]
    }
    review_rows: list[dict[str, Any]] = []
    for row in prior_payload["review_rows"]:
        suggestion = suggestion_by_decision[str(row["decision_id"])]
        evidence_map = evidence_by_decision.get(str(row["decision_id"]), {})
        selected = [
            evidence_map[evidence_id]
            for evidence_id in suggestion["suggested_evidence_ids"]
            if evidence_id in evidence_map
        ]
        review_rows.append(
            {
                **row,
                "source_quote": " | ".join(
                    str(item.get("exact_text") or "") for item in selected
                ),
                "canonical_locator": [
                    item.get("canonical_locator") or {} for item in selected
                ],
                "llm_status": suggestion["llm_status"],
                "llm_suggested_decision": suggestion["llm_suggested_decision"],
                "llm_suggested_target_ids": suggestion["suggested_target_ids"],
                "llm_suggested_evidence_ids": suggestion[
                    "suggested_evidence_ids"
                ],
                "llm_confidence": suggestion["confidence"],
                "llm_reason": suggestion["reason"],
                "llm_review_priority": suggestion["review_priority"],
                "llm_python_validation_errors": suggestion[
                    "python_validation_errors"
                ],
                "evidence_projection": selected,
                "review_decision": "",
                "corrected_target_ids": "",
                "replacement_evidence_ids": "",
                "reviewer_comment": "",
            }
        )
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "workbook_suggestion_payload.json",
        {
            "version": f"{VERSION}-workbook-payload-v1",
            "matrix": matrix,
            "suggestions": suggestions,
            "review_rows": review_rows,
            "report": report,
        },
    )
    return report


def write_workbook_config(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    source_paths = stage4b1._paths(settings)  # noqa: SLF001
    delivery = (
        settings.project_root
        / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
        / VERSION
    )
    workbooks: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        root = (
            settings.literature_v2_stage4b_root
            / "real"
            / document_id
            / "revisions"
            / VERSION
        )
        source = source_paths["delivery"] / f"{document_id}_stage4a_review.xlsx"
        workbooks.append(
            {
                "document_id": document_id,
                "source_workbook": str(source),
                "source_sha256": _sha(source),
                "output_workbook": str(
                    root / f"{document_id}_stage4b1_suggestions.xlsx"
                ),
                "delivery_workbook": str(
                    delivery / f"{document_id}_stage4b1_suggestions.xlsx"
                ),
                "preview_dir": str(root / "previews"),
                "validation_path": str(root / "workbook_validation.json"),
            }
        )
    config = {
        "version": f"{VERSION}-workbook-builder-config-v1",
        "payload_path": str(paths["output"] / "workbook_suggestion_payload.json"),
        "report_path": str(paths["output"] / "llm_review_report.json"),
        "proposal_sha256": APPROVED_PROPOSAL_SHA256,
        "request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "workbooks": workbooks,
    }
    _write_once(paths["output"] / "workbook_builder_config.json", config)
    return config


def complete_workbooks(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    report = _json(paths["output"] / "llm_review_report.json")
    config = _json(paths["output"] / "workbook_builder_config.json")
    workbook_results: dict[str, Any] = {}
    for entry in config["workbooks"]:
        document_id = str(entry["document_id"])
        validation = _json(Path(entry["validation_path"]))
        workbook = Path(entry["output_workbook"])
        delivery = Path(entry["delivery_workbook"])
        if not validation.get("valid"):
            raise OutputRemediationError(f"{document_id}: suggestion workbook invalid")
        if validation.get("output_workbook_sha256") != _sha(workbook):
            raise OutputRemediationError(f"{document_id}: suggestion workbook changed")
        if _sha(delivery) != _sha(workbook):
            raise OutputRemediationError(f"{document_id}: delivery workbook changed")
        workbook_results[document_id] = validation
    report["workbook_revision"] = VERSION
    report["workbooks"] = workbook_results
    report["artifact_validation"] = "valid"
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "llm_review_report.json", report
    )
    stable = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["output"] / "routing/routing_usage.csv"),
        "checkpoint_sha256": _sha(paths["output"] / "execution_checkpoint.json"),
        "suggestions_sha256": _sha(paths["output"] / "llm_review_suggestions.jsonl"),
        "issues_sha256": _sha(paths["output"] / "llm_review_issues.jsonl"),
        "report_sha256": _sha(paths["output"] / "llm_review_report.json"),
        "workbooks": {
            document_id: validation["output_workbook_sha256"]
            for document_id, validation in workbook_results.items()
        },
    }
    manifest = {
        "version": f"{VERSION}-artifact-manifest-v1",
        "status": "valid",
        "proposal_sha256": APPROVED_PROPOSAL_SHA256,
        "request_set_sha256": APPROVED_REQUEST_SET_SHA256,
        "files": {
            path.name: _sha(path)
            for path in sorted(paths["output"].iterdir())
            if path.is_file()
            and path.name not in {"artifact_manifest.json", "resume_proof.json"}
        },
        "workbooks": workbook_results,
        "formal_package_mutated": False,
        "human_columns_mutated": False,
    }
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "artifact_manifest.json", manifest
    )
    before = {
        **stable,
        "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json"),
    }
    resumed = execute(project_root)
    after = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["output"] / "routing/routing_usage.csv"),
        "checkpoint_sha256": _sha(paths["output"] / "execution_checkpoint.json"),
        "suggestions_sha256": _sha(paths["output"] / "llm_review_suggestions.jsonl"),
        "issues_sha256": _sha(paths["output"] / "llm_review_issues.jsonl"),
        "report_sha256": _sha(paths["output"] / "llm_review_report.json"),
        "workbooks": before["workbooks"],
        "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json"),
    }
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": resumed.get("resumed") is True,
        "provider_calls_added": resumed.get("resume_provider_calls_added"),
        "unchanged": before == after,
        "before": before,
        "after": after,
    }
    if not (
        proof["resumed"]
        and proof["provider_calls_added"] == 0
        and proof["unchanged"]
    ):
        raise OutputRemediationError("Stage4B-1 remediation resume proof failed")
    implementation._write_json(  # noqa: SLF001
        paths["output"] / "resume_proof.json", proof
    )
    return {**report, "resume_proof": proof}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--write-workbook-config", action="store_true")
    parser.add_argument("--complete-workbooks", action="store_true")
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    if args.write_workbook_config:
        result = write_workbook_config(project_root)
    elif args.complete_workbooks:
        result = complete_workbooks(project_root)
    elif args.plan_only:
        result = plan(project_root)
    else:
        result = execute(project_root)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
