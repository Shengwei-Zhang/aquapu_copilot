# ruff: noqa: E501
"""High-impact, suggestion-only Stage 4B-1 review for Expansion R2.

The workflow is deliberately narrow: only unresolved Stage 3B dependencies
that can unlock a currently quarantined Measurement and that already have
valid canonical Sample options are submitted.  Provider output is advisory;
formal packages and human review columns remain immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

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
from backend.services.literature.production_expansion_r2_stage4a_r1 import (
    DELIVERY_DIRECTORY,
    DOCUMENTS,
    STAGE3C_REVISION,
)
from backend.services.literature.production_expansion_r2_stage4a_r1 import (
    VERSION as STAGE4A_REVISION,
)
from backend.services.literature.production_expansion_r2_stage4a_r1 import (
    _preflight as stage4a_preflight,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)

VERSION = "production-expansion-r2-stage4b1-high-impact-review-r1"
PROMPT_VERSION = "production-expansion-r2-high-impact-review-v1"
SCHEMA_VERSION = "production-expansion-r2-high-impact-review-schema-v1"
VALIDATOR_VERSION = "production-expansion-r2-high-impact-review-validator-v1"
PLAN_REVISION = "production-expansion-r2-stage3b-zero-call-plan-r1"
STAGE3B_EXECUTION_REVISION = "production-expansion-r2-stage3b-execution-r1"
STAGE3A_REVISION = "production-expansion-r2-stage3a-completeness-execution-r1"
OUTPUT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "production-expansion-r2-stage4b1-high-impact-review-r1"
)

BASELINE = {"billable_calls": 376, "input_tokens": 2_620_491, "output_tokens": 1_203_589}
HARD_LIMITS = {"billable_calls": 400, "input_tokens": 2_916_409, "output_tokens": 1_311_779}
MAX_FORMAL_BATCHES = 8
MAX_TRANSPORT_RETRIES = 4
MAX_TARGETS = 8
MAX_INPUT_PER_REQUEST = 45_000
MAX_WORST_OUTPUT = 6_000
MAX_OUTPUT_TOKENS = 6_000
ELIGIBLE_MEASUREMENT_DISPOSITIONS = {"sample_link_required", "both_links_required"}
TERMINAL_BLOCKED = {"unresolved_for_review", "quarantined_dependency"}
ALLOWED_DECISIONS = {
    "link_existing",
    "keep_distinct",
    "assign_sample",
    "relink_method",
    "keep_unresolved",
    "reject_candidate",
    "request_manual_table_evidence",
}


class ReviewItem(BaseModel):
    decision_id: str
    suggested_decision: Literal[
        "link_existing",
        "keep_distinct",
        "assign_sample",
        "relink_method",
        "keep_unresolved",
        "reject_candidate",
        "request_manual_table_evidence",
    ]
    suggested_target_ids: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=1200)
    review_priority: Literal["high", "medium", "low"]


class ReviewBatch(BaseModel):
    items: list[ReviewItem] = Field(default_factory=list)


class ExpansionReviewError(RuntimeError):
    """Fail-closed Stage 4B-1 error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ExpansionReviewError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    _atomic(path, json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic(
        path,
        b"".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8") + b"\n"
            for row in rows
        ),
    )


def _write_once(path: Path, payload: Any) -> None:
    data = json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8") + b"\n"
    if path.exists():
        if path.read_bytes() != data:
            mismatch = path.with_name(f"{path.stem}.mismatch-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}{path.suffix}")
            _atomic(mismatch, data)
            raise ExpansionReviewError(f"write-once artifact mismatch: {path}")
        return
    _atomic(path, data)


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    output = settings.project_root / OUTPUT_REL
    stage3a_run = scale / STAGE3A_REVISION
    return {
        "output": output,
        "plan": scale / PLAN_REVISION,
        "stage3b_run": scale / STAGE3B_EXECUTION_REVISION,
        "stage3a_run": stage3a_run,
        "ledger": stage3a_run / "canary_stage3a_r2_ledger.json",
        "routing": output / "routing/routing_usage.csv",
        "run_lock": output / "run.lock",
        "stage3a_docs": settings.literature_v2_stage3a_root / "real",
        "stage3b_docs": settings.literature_v2_stage3b_root / "real",
        "stage3c_docs": settings.literature_v2_stage3c_root / "real",
        "stage4a_docs": settings.literature_v2_stage4a_root / "real",
        "delivery": settings.project_root / DELIVERY_DIRECTORY,
    }


def _tree_hash(root: Path) -> str:
    rows = [
        {"path": str(path.relative_to(root)), "sha256": _sha(path)}
        for path in sorted(root.rglob("*"))
        if path.is_file() and not path.name.startswith(".")
    ]
    return canonical_request_payload_hash(rows)


def _verify_inputs(
    settings: Settings,
    paths: dict[str, Path],
    *,
    allow_checkpoint_ledger_growth: bool = False,
) -> dict[str, Any]:
    frozen_path = paths["output"] / "stage4b1_input_freeze_manifest.json"
    frozen_existing = _json(frozen_path) if frozen_path.is_file() else None
    stage4a_hash = (
        str(frozen_existing["stage4a_preflight_sha256"])
        if allow_checkpoint_ledger_growth and frozen_existing is not None
        else canonical_request_payload_hash(stage4a_preflight(settings))
    )
    ledger = _json(paths["ledger"]).get("cumulative_usage")
    if not allow_checkpoint_ledger_growth and ledger != BASELINE:
        raise ExpansionReviewError(f"ledger changed: {ledger}")
    if allow_checkpoint_ledger_growth:
        if not isinstance(ledger, dict):
            raise ExpansionReviewError("current ledger payload is invalid")
        checkpoint_path = paths["output"] / "execution_checkpoint.json"
        checkpoint = _json(checkpoint_path) if checkpoint_path.is_file() else {}
        if ledger != checkpoint.get("ledger_after"):
            raise ExpansionReviewError("current ledger does not match Stage4B-1 checkpoint")
        if any(int(ledger[key]) > HARD_LIMITS[key] for key in HARD_LIMITS):
            raise ExpansionReviewError("current ledger exceeds Stage4B-1 hard limits")
    if paths["run_lock"].exists():
        raise ExpansionReviewError("Stage4B-1 run.lock exists")
    documents: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        stage3b_active = (
            paths["stage3b_docs"]
            / document_id
            / "revisions/production-expansion-r2-stage3b-execution-r1-reconciliation-r2/active_artifacts"
        )
        stage3c_active = paths["stage3c_docs"] / document_id / "revisions" / STAGE3C_REVISION / "active_artifacts"
        stage4a_active = paths["stage4a_docs"] / document_id / "revisions" / STAGE4A_REVISION / "active_artifacts"
        validation = _json(stage4a_active / "workbook_validation.json")
        workbook = stage4a_active / "review_workbook.xlsx"
        delivery = paths["delivery"] / f"{document_id}_stage4a_review.xlsx"
        recorded_workbook_sha = validation.get("workbook_sha256") or (
            validation.get("workbook_manifest") or {}
        ).get("workbook_sha256")
        if not validation.get("valid") or (
            recorded_workbook_sha is not None
            and recorded_workbook_sha != _sha(workbook)
        ):
            raise ExpansionReviewError(f"{document_id} Stage4A validation changed")
        if _sha(delivery) != _sha(workbook):
            raise ExpansionReviewError(f"{document_id} delivery workbook changed")
        documents[document_id] = {
            "stage3b_artifact_set_sha256": _tree_hash(stage3b_active),
            "stage3c_artifact_set_sha256": _tree_hash(stage3c_active),
            "stage4a_artifact_set_sha256": _tree_hash(stage4a_active),
            "source_workbook": str(delivery),
            "source_workbook_sha256": _sha(delivery),
            "stage4a_workbook_validation_sha256": _sha(stage4a_active / "workbook_validation.json"),
        }
    relation_results = sorted((paths["stage3b_run"] / "relation_results").glob("*.json"))
    if len(relation_results) != 29:
        raise ExpansionReviewError("Stage3B relation result count changed")
    manifest = {
        "version": f"{VERSION}-input-freeze-v1",
        "stage4a_preflight_sha256": stage4a_hash,
        "documents": documents,
        "relation_packs_sha256": _sha(paths["plan"] / "stage3b_relation_packs.jsonl"),
        "measurement_matrix_sha256": _sha(paths["plan"] / "stage3b_measurement_linkage_matrix.jsonl"),
        "relation_results_sha256": canonical_request_payload_hash(
            [{"path": path.name, "sha256": _sha(path)} for path in relation_results]
        ),
        "ledger_baseline": BASELINE,
        "ledger_sha256": (
            str(frozen_existing["ledger_sha256"])
            if allow_checkpoint_ledger_growth and frozen_existing is not None
            else _sha(paths["ledger"])
        ),
        "stage3b_routing_sha256": _sha(paths["stage3b_run"] / "routing/routing_usage.csv"),
        "provider_mock_fallback_ocr_before": [376, 0, 0, 0],
        "run_lock": False,
    }
    manifest["input_freeze_sha256"] = canonical_request_payload_hash(manifest)
    if allow_checkpoint_ledger_growth and frozen_existing is not None and manifest != frozen_existing:
        raise ExpansionReviewError("non-ledger frozen input changed during Stage4B-1")
    return manifest


def _formal_options(paths: dict[str, Path], document_id: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    package_path = (
        paths["stage3b_docs"]
        / document_id
        / "revisions/production-expansion-r2-stage3b-execution-r1-reconciliation-r2/active_artifacts/resolved_document_package.json"
    )
    package = _json(package_path)
    samples = [
        {
            "sample_id": row["sample_id"],
            "sample_code": row.get("sample_code"),
            "sample_name": row.get("canonical_sample_name") or row.get("display_name"),
            "identity_evidence_ids": row.get("identity_evidence_ids") or [],
        }
        for row in package.get("samples") or []
    ]
    methods = [
        {
            "test_method_id": row["test_method_id"],
            "property_code": row.get("canonical_property_code"),
            "conditioning_state": row.get("conditioning_state"),
            "conditioning_medium": row.get("conditioning_medium"),
            "conditioning_duration": row.get("conditioning_duration"),
            "substrate_pair": row.get("substrate_pair") or [],
            "test_rate": row.get("test_rate"),
            "peel_angle": row.get("peel_angle"),
            "temperature": row.get("test_temperature"),
            "standard": row.get("standard_canonical") or row.get("standard"),
            "instrument": row.get("instrument"),
            "evidence_ids": row.get("evidence_ids") or [],
        }
        for row in package.get("test_methods") or []
    ]
    return samples, methods


def _decision_matrix(paths: dict[str, Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    packs = _jsonl(paths["plan"] / "stage3b_relation_packs.jsonl")
    measurement_rows = _jsonl(paths["plan"] / "stage3b_measurement_linkage_matrix.jsonl")
    measurement_by_id = {str(row["candidate_id"]): row for row in measurement_rows}
    results = {
        str(row["pack_id"]): row
        for row in (_json(path) for path in sorted((paths["stage3b_run"] / "relation_results").glob("*.json")))
    }
    candidates: dict[str, dict[str, dict[str, Any]]] = {}
    for document_id in DOCUMENTS:
        candidate_path = (
            paths["stage3a_docs"]
            / document_id
            / "revisions"
            / STAGE3A_REVISION
            / "active_artifacts/extraction_candidates.jsonl"
        )
        candidates[document_id] = {str(row["candidate_id"]): row for row in _jsonl(candidate_path)}

    dependency_impact: Counter[str] = Counter()
    potential_by_document: Counter[str] = Counter()
    for row in measurement_rows:
        if row.get("disposition") not in ELIGIBLE_MEASUREMENT_DISPOSITIONS:
            continue
        potential_by_document[str(row["document_id"])] += 1
        for candidate_id in row.get("method_candidate_ids") or []:
            dependency_impact[str(candidate_id)] += 1

    provider_targets: list[dict[str, Any]] = []
    matrix: list[dict[str, Any]] = []
    for pack in packs:
        document_id = str(pack["document_id"])
        result = results.get(str(pack["pack_id"])) or {}
        terminal = str(result.get("terminal_status") or "")
        samples, methods = _formal_options(paths, document_id)
        sample_ids = {str(row["sample_id"]) for row in samples}
        method_ids = {str(row["test_method_id"]) for row in methods}
        target_ids: list[str] = []
        if pack["pack_kind"] == "measurement_linkage" and terminal in TERMINAL_BLOCKED:
            target_ids = [
                candidate_id
                for candidate_id in pack["candidate_ids"]
                if (measurement_by_id.get(str(candidate_id)) or {}).get("disposition") in ELIGIBLE_MEASUREMENT_DISPOSITIONS
            ]
        elif pack["pack_kind"] == "test_method_identity" and terminal in TERMINAL_BLOCKED:
            target_ids = [
                candidate_id
                for candidate_id in pack["candidate_ids"]
                if dependency_impact.get(str(candidate_id), 0) > 0
            ]
        if not target_ids:
            continue
        provider_eligible = bool(sample_ids) and document_id == "LIT-6CE9F328EE0B"
        for candidate_id in target_ids:
            candidate = candidates[document_id][str(candidate_id)]
            measurement = measurement_by_id.get(str(candidate_id))
            property_code = candidate.get("canonical_field_code") or (candidate.get("raw_payload") or {}).get("canonical_property_code")
            compatible_methods = [
                row for row in methods if not property_code or row.get("property_code") == property_code
            ]
            allowed_targets = sorted(sample_ids)
            if pack["pack_kind"] == "measurement_linkage":
                allowed_targets += sorted(
                    method_ids.intersection((measurement or {}).get("canonical_test_method_ids") or [])
                    or {str(row["test_method_id"]) for row in compatible_methods}
                )
                impact = 1
            else:
                allowed_targets += sorted(method_ids)
                allowed_targets += sorted(set(pack["candidate_ids"]) - {str(candidate_id)})
                impact = dependency_impact.get(str(candidate_id), 0)
            decision_id = "EXP-R2-REVIEW-" + hashlib.sha256(
                f"{document_id}|{pack['pack_id']}|{candidate_id}".encode()
            ).hexdigest()[:20].upper()
            row = {
                "decision_id": decision_id,
                "document_id": document_id,
                "pack_id": pack["pack_id"],
                "pack_kind": pack["pack_kind"],
                "candidate_id": candidate_id,
                "stage3b_terminal_status": terminal,
                "downstream_impacted_measurement_count": impact,
                "tier": "A",
                "provider_disposition": "provider_required" if provider_eligible else "deterministic_defer_no_canonical_sample",
            }
            matrix.append(row)
            if not provider_eligible:
                continue
            provider_targets.append(
                {
                    **row,
                    "candidate": {
                        "candidate_id": candidate_id,
                        "candidate_type": candidate.get("candidate_type"),
                        "canonical_field_code": property_code,
                        "validation_status": candidate.get("validation_status"),
                        "issue_codes": candidate.get("issue_codes") or [],
                        "raw_payload": candidate.get("raw_payload") or {},
                        "header_path": candidate.get("header_path") or [],
                        "table_id": candidate.get("table_id"),
                        "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
                        "source_scope": candidate.get("source_scope"),
                    },
                    "evidence_whitelist": pack.get("evidence_projection") or [],
                    "allowed_evidence_ids": pack.get("allowed_evidence_ids") or [],
                    "allowed_target_ids": allowed_targets,
                    "allowed_samples": samples,
                    "allowed_test_methods": compatible_methods if pack["pack_kind"] == "measurement_linkage" else methods,
                    "constraints": {
                        "suggestion_only": True,
                        "human_confirmation_required": True,
                        "formal_entity_creation_forbidden": True,
                        "cross_document_relation_forbidden": True,
                    },
                }
            )
    return (
        sorted(matrix, key=lambda row: (row["document_id"], row["pack_id"], row["candidate_id"])),
        sorted(provider_targets, key=lambda row: (row["document_id"], row["pack_id"], row["candidate_id"])),
    )


SYSTEM_PROMPT = """You are an evidence-bound literature review assistant. Return suggestions only.
Use only candidate, target and evidence IDs supplied in the current decision. Never create
entities, values, units, fields, evidence, or cross-document links. A Measurement may be
assigned only when its row/header/caption evidence identifies the Sample. A TestMethod may
be linked only when property and all stated conditioning fields are compatible. Similar text
with another locator is not evidence. If the supplied evidence is insufficient, return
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
                    "allowed_decisions": sorted(ALLOWED_DECISIONS),
                    "human_columns_immutable": True,
                    "formal_package_immutable": True,
                },
                ensure_ascii=False,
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
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": MAX_OUTPUT_TOKENS,
            "strict_no_recovery": True,
        },
    )


def _freeze_batch(executor: Any, sequence: int, targets: list[dict[str, Any]]) -> dict[str, Any]:
    document_id = str(targets[0]["document_id"])
    pack_id = str(targets[0]["pack_id"])
    batch_id = f"EXP-R2-S4B1-{sequence:03d}-{pack_id}"
    messages = _messages(targets)
    context = _context(document_id, batch_id, sum(len(row["content"]) for row in messages) // 3)
    decision = executor.router.route(context)
    request = build_provider_request(decision, _with_response_schema(messages, ReviewBatch))
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "pack_id": pack_id,
        "decision_ids": [row["decision_id"] for row in targets],
        "targets": targets,
        "messages": messages,
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_output_tokens": decision.max_output_tokens,
        "canonical_request_sha256": canonical_request_payload_hash(request),
        "cache_key": cache_key,
        "serialized_input_tokens": estimate_serialized_request_tokens(request),
        "worst_case_json_tokens": 250 + 500 * len(targets),
    }


def _build_plan(settings: Settings, paths: dict[str, Path], frozen: dict[str, Any], matrix: list[dict[str, Any]], targets: list[dict[str, Any]]) -> dict[str, Any]:
    planner_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 1,
            "deepseek_repair_retries": 0,
            "deepseek_routing_cache_dir": paths["output"] / "cache",
            "deepseek_routing_usage_path": paths["routing"],
        }
    )
    executor = create_routed_executor(planner_settings, provider=MockLLMClient())
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        grouped[str(target["pack_id"])].append(target)
    batches = [
        _freeze_batch(executor, sequence, grouped[pack_id])
        for sequence, pack_id in enumerate(sorted(grouped), start=1)
    ]
    if any(len(row["decision_ids"]) > MAX_TARGETS for row in batches):
        raise ExpansionReviewError("review batch target limit exceeded")
    input_tokens = sum(int(row["serialized_input_tokens"]) for row in batches)
    output_tokens = sum(int(row["worst_case_json_tokens"]) for row in batches)
    projected_input = BASELINE["input_tokens"] + ceil(input_tokens * 1.35)
    projected_output = BASELINE["output_tokens"] + ceil(output_tokens * 1.5)
    request_rows = [
        {"batch_id": row["batch_id"], "request_sha256": row["canonical_request_sha256"], "cache_key": row["cache_key"]}
        for row in batches
    ]
    gates = {
        "provider_batches_le_8": len(batches) <= MAX_FORMAL_BATCHES,
        "targets_per_batch_le_8": all(len(row["decision_ids"]) <= MAX_TARGETS for row in batches),
        "input_per_request_lt_45000": all(row["serialized_input_tokens"] < MAX_INPUT_PER_REQUEST for row in batches),
        "worst_case_output_lt_6000": all(row["worst_case_json_tokens"] < MAX_WORST_OUTPUT for row in batches),
        "pro_high_zero": all(row["thinking"] != "high" for row in batches),
        "request_sha_unique": len({row["request_sha256"] for row in request_rows}) == len(request_rows),
        "cache_key_unique": len({row["cache_key"] for row in request_rows}) == len(request_rows),
        "same_wave_dependency_zero": True,
        "projected_input_within_cap": projected_input <= HARD_LIMITS["input_tokens"],
        "projected_output_within_cap": projected_output <= HARD_LIMITS["output_tokens"],
        "attempts_within_cap": BASELINE["billable_calls"] + len(batches) + MAX_TRANSPORT_RETRIES <= HARD_LIMITS["billable_calls"],
    }
    return {
        "version": VERSION,
        "status": "provider_ready" if all(gates.values()) else "awaiting_explicit_budget_approval",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "decision_count": len(matrix),
        "provider_target_count": len(targets),
        "deterministic_defer_count": sum(row["provider_disposition"] != "provider_required" for row in matrix),
        "provider_batch_count": len(batches),
        "batches": batches,
        "request_set_sha256": canonical_request_payload_hash(request_rows),
        "execution_id_set_sha256": canonical_request_payload_hash([row["batch_id"] for row in batches]),
        "route_distribution": dict(Counter(f"{row['model_tier']}/{row['reasoning_effort']}" for row in batches)),
        "exact_serialized_input_tokens": input_tokens,
        "worst_case_json_tokens": output_tokens,
        "budget": {
            "baseline": BASELINE,
            "hard_limits": HARD_LIMITS,
            "formal_review_batches": len(batches),
            "structured_repair_reserve": 0,
            "transport_retry_reserve": MAX_TRANSPORT_RETRIES,
            "projected_cumulative_input_with_1_35": projected_input,
            "projected_cumulative_output_with_1_5": projected_output,
        },
        "gates": gates,
        "all_execution_gates_passed": all(gates.values()),
    }


def plan(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    frozen = _verify_inputs(settings, paths)
    matrix, targets = _decision_matrix(paths)
    runs = [_build_plan(settings, paths, frozen, matrix, targets) for _ in range(3)]
    run_hashes = [canonical_request_payload_hash(row) for row in runs]
    if len(set(run_hashes)) != 1:
        raise ExpansionReviewError("three zero-call review plans are not stable")
    proposal = runs[0]
    _write_once(paths["output"] / "stage4b1_input_freeze_manifest.json", frozen)
    _write_jsonl(paths["output"] / "high_impact_decision_matrix.jsonl", matrix)
    _write_once(paths["output"] / "llm_review_targets.json", targets)
    _write_once(paths["output"] / "llm_review_request_plan.json", proposal)
    proof = {
        "version": f"{VERSION}-stability-proof-v1",
        "stable": True,
        "run_plan_sha256": run_hashes,
        "request_set_sha256": [row["request_set_sha256"] for row in runs],
        "ledger_unchanged": True,
        "stage3b_stage3c_stage4a_unchanged": True,
        "provider_calls_added": 0,
    }
    _write_once(paths["output"] / "llm_review_stability_proof.json", proof)
    return {
        "status": proposal["status"],
        "proposal_sha256": _sha(paths["output"] / "llm_review_request_plan.json"),
        "request_set_sha256": proposal["request_set_sha256"],
        "provider_target_count": proposal["provider_target_count"],
        "deterministic_defer_count": proposal["deterministic_defer_count"],
        "provider_batch_count": proposal["provider_batch_count"],
        "route_distribution": proposal["route_distribution"],
        "exact_serialized_input_tokens": proposal["exact_serialized_input_tokens"],
        "worst_case_json_tokens": proposal["worst_case_json_tokens"],
        "all_execution_gates_passed": proposal["all_execution_gates_passed"],
        "stability_proof_sha256": _sha(paths["output"] / "llm_review_stability_proof.json"),
    }


def _validate_suggestion(item: ReviewItem, target: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    allowed_targets = set(target.get("allowed_target_ids") or [])
    allowed_evidence = set(target.get("allowed_evidence_ids") or [])
    locator_by_evidence = {str(row["evidence_id"]): row for row in target.get("evidence_whitelist") or []}
    if item.suggested_decision not in ALLOWED_DECISIONS:
        errors.append("decision_not_allowed")
    if not set(item.suggested_target_ids).issubset(allowed_targets):
        errors.append("target_outside_whitelist")
    if not set(item.evidence_ids).issubset(allowed_evidence):
        errors.append("evidence_outside_whitelist")
    if any(evidence_id not in locator_by_evidence for evidence_id in item.evidence_ids):
        errors.append("evidence_locator_unresolved")
    if item.suggested_decision in {"link_existing", "assign_sample", "relink_method"} and not item.suggested_target_ids:
        errors.append("link_without_target")
    if item.suggested_decision in {"link_existing", "assign_sample", "relink_method"} and not item.evidence_ids:
        errors.append("link_without_evidence")
    candidate = target.get("candidate") or {}
    if candidate.get("validation_status") == "dropped" or candidate.get("stage2_context_unresolved"):
        errors.append("excluded_candidate_dependency")
    target_methods = {row["test_method_id"]: row for row in target.get("allowed_test_methods") or []}
    property_code = candidate.get("canonical_field_code")
    for target_id in item.suggested_target_ids:
        method = target_methods.get(target_id)
        if method and property_code and method.get("property_code") and method["property_code"] != property_code:
            errors.append("test_method_property_incompatible")
    status = "rejected_by_validator" if errors else "unresolved" if item.suggested_decision == "keep_unresolved" else "llm_validated_provisional"
    return {
        "suggestion_id": "LLMSUG-" + hashlib.sha256(item.decision_id.encode()).hexdigest()[:16].upper(),
        "document_id": target["document_id"],
        "decision_id": item.decision_id,
        "pack_id": target["pack_id"],
        "candidate_id": target["candidate_id"],
        "llm_suggested_decision": item.suggested_decision if not errors else "keep_unresolved",
        "suggested_target_ids": item.suggested_target_ids,
        "suggested_evidence_ids": item.evidence_ids,
        "confidence": item.confidence,
        "reason": item.reason,
        "review_priority": item.review_priority,
        "llm_status": status,
        "python_validation_errors": errors,
        "human_accepted": False,
        "formal_package_mutated": False,
    }


def _deferred(target: dict[str, Any], reason: str) -> dict[str, Any]:
    return _validate_suggestion(
        ReviewItem(
            decision_id=target["decision_id"],
            suggested_decision="keep_unresolved",
            confidence=0,
            reason=reason[:1200],
            review_priority="high",
        ),
        target,
    )


def _update_ledger(path: Path, delta: dict[str, int]) -> dict[str, int]:
    payload = _json(path)
    current = cast(dict[str, int], payload["cumulative_usage"])
    updated = {key: int(current[key]) + int(delta[key]) for key in current}
    if any(updated[key] > HARD_LIMITS[key] for key in HARD_LIMITS):
        raise ExpansionReviewError("Stage4B-1 cumulative budget exceeded")
    payload["cumulative_usage"] = updated
    _write_json(path, payload)
    return updated


def execute(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    checkpoint_path = paths["output"] / "execution_checkpoint.json"
    if checkpoint_path.is_file() and _json(checkpoint_path).get("completed") is True:
        if (paths["output"] / "llm_review_report.json").is_file():
            return {
                **_json(paths["output"] / "llm_review_report.json"),
                "resumed": True,
                "resume_provider_calls_added": 0,
            }
        return finalize(project_root)
    plan_result = plan(project_root)
    if not plan_result["all_execution_gates_passed"]:
        return plan_result
    proposal = _json(paths["output"] / "llm_review_request_plan.json")
    frozen = _verify_inputs(settings, paths)
    if proposal["input_freeze_sha256"] != frozen["input_freeze_sha256"]:
        raise ExpansionReviewError("frozen inputs changed before provider execution")
    approval = {
        "version": f"{VERSION}-execution-approval-v1",
        "scope": "high-impact suggestions only",
        "proposal_sha256": _sha(paths["output"] / "llm_review_request_plan.json"),
        "request_set_sha256": proposal["request_set_sha256"],
        "baseline": BASELINE,
        "hard_limits": HARD_LIMITS,
        "formal_batches": proposal["provider_batch_count"],
        "transport_retry_reserve": MAX_TRANSPORT_RETRIES,
        "structured_repair_reserve": 0,
        "formal_package_mutation_authorized": False,
        "human_column_mutation_authorized": False,
    }
    _write_once(paths["output"] / "stage4b1_execution_approval.json", approval)
    checkpoint = (
        _json(checkpoint_path)
        if checkpoint_path.exists()
        else {
            "version": VERSION,
            "proposal_sha256": approval["proposal_sha256"],
            "completed_batches": {},
            "failed_batches": {},
            "suggestions": {},
            "provider_attempts": 0,
            "transport_retry_count": 0,
            "structured_repair_count": 0,
            "cache_hits": 0,
            "ledger_after": BASELINE,
        }
    )
    current = cast(dict[str, int], _json(paths["ledger"])["cumulative_usage"])
    if current != checkpoint["ledger_after"]:
        raise ExpansionReviewError("ledger changed outside Stage4B-1 checkpoint")
    if checkpoint.get("completed") is True and (paths["output"] / "llm_review_report.json").is_file():
        return {**_json(paths["output"] / "llm_review_report.json"), "resumed": True, "resume_provider_calls_added": 0}
    targets = {row["decision_id"]: row for row in cast(list[dict[str, Any]], json.loads((paths["output"] / "llm_review_targets.json").read_text()))}
    _write_json(paths["run_lock"], {"pid": os.getpid(), "version": VERSION})
    runtime_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 1,
            "deepseek_repair_retries": 0,
            "deepseek_routing_cache_dir": paths["output"] / "cache",
            "deepseek_routing_usage_path": paths["routing"],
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
            max_billable_calls=HARD_LIMITS["billable_calls"] - current["billable_calls"],
            max_input_tokens=HARD_LIMITS["input_tokens"] - current["input_tokens"],
            max_output_tokens=HARD_LIMITS["output_tokens"] - current["output_tokens"],
        ),
    )
    executor = create_routed_executor(runtime_settings, provider=budgeted)
    last_snapshot = budgeted.snapshot()
    try:
        for batch in proposal["batches"]:
            batch_id = str(batch["batch_id"])
            if batch_id in checkpoint["completed_batches"] or batch_id in checkpoint["failed_batches"]:
                continue
            context = _context(str(batch["document_id"]), batch_id, int(batch["serialized_input_tokens"]))
            decision = executor.router.route(context)
            request = build_provider_request(decision, _with_response_schema(batch["messages"], ReviewBatch))
            if canonical_request_payload_hash(request) != batch["canonical_request_sha256"]:
                raise ExpansionReviewError(f"request hash changed: {batch_id}")
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=batch["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            if cache_key != batch["cache_key"]:
                raise ExpansionReviewError(f"cache key changed: {batch_id}")
            raw.bind(
                RawCaptureContext(
                    document_id=batch["document_id"],
                    execution_unit_id=batch_id,
                    attempt_id=f"{batch_id}-attempt-1",
                    canonical_request_sha256=batch["canonical_request_sha256"],
                    cache_key=cache_key,
                    provider="deepseek",
                    model=str(decision.model_name),
                    route={"task_type": TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value, "model_tier": decision.model_tier.value},
                    thinking={"mode": decision.thinking_mode.value, "reasoning_effort": decision.reasoning_effort},
                )
            )
            try:
                result = executor.execute(
                    context=context,
                    messages=batch["messages"],
                    response_model=ReviewBatch,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                )
                parsed = result.parsed_result if isinstance(result.parsed_result, ReviewBatch) else ReviewBatch.model_validate(result.parsed_result)
                returned = [row.decision_id for row in parsed.items]
                if len(returned) != len(set(returned)) or set(returned) != set(batch["decision_ids"]):
                    raise ValueError("decision coverage mismatch")
                validated = [_validate_suggestion(row, targets[row.decision_id]) for row in parsed.items]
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
                    checkpoint["suggestions"][decision_id] = _deferred(targets[decision_id], f"{type(exc).__name__}: {exc}")
                checkpoint["failed_batches"][batch_id] = {
                    "decision_ids": batch["decision_ids"],
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1200],
                    "raw_capture": raw.last_capture,
                }
            snapshot = budgeted.snapshot()
            delta = {key: int(snapshot[key]) - int(last_snapshot[key]) for key in ("billable_calls", "input_tokens", "output_tokens")}
            metrics = budgeted.last_call_metrics
            checkpoint["transport_retry_count"] += int(metrics.retry_count or 0) if metrics else 0
            if checkpoint["transport_retry_count"] > MAX_TRANSPORT_RETRIES:
                raise ExpansionReviewError("transport retry reserve exceeded")
            checkpoint["provider_attempts"] += delta["billable_calls"]
            checkpoint["ledger_after"] = _update_ledger(paths["ledger"], delta)
            checkpoint["last_batch_id"] = batch_id
            _write_json(checkpoint_path, checkpoint)
            last_snapshot = snapshot
        checkpoint["completed"] = True
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        _write_json(checkpoint_path, checkpoint)
    finally:
        paths["run_lock"].unlink(missing_ok=True)
    return finalize(project_root)


def finalize(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    frozen = _verify_inputs(settings, paths, allow_checkpoint_ledger_growth=True)
    matrix = _jsonl(paths["output"] / "high_impact_decision_matrix.jsonl")
    checkpoint = _json(paths["output"] / "execution_checkpoint.json")
    suggestions = [checkpoint["suggestions"][row["decision_id"]] for row in matrix if row["provider_disposition"] == "provider_required"]
    for row in matrix:
        if row["provider_disposition"] == "provider_required":
            continue
        suggestions.append(
            {
                "suggestion_id": "LLMSUG-" + hashlib.sha256(row["decision_id"].encode()).hexdigest()[:16].upper(),
                "document_id": row["document_id"],
                "decision_id": row["decision_id"],
                "pack_id": row["pack_id"],
                "candidate_id": row["candidate_id"],
                "llm_suggested_decision": "keep_unresolved",
                "suggested_target_ids": [],
                "suggested_evidence_ids": [],
                "confidence": 0,
                "reason": "No canonical Sample option exists in the frozen formal package; no provider call was made.",
                "review_priority": "high",
                "llm_status": "defer_to_human",
                "python_validation_errors": ["no_canonical_sample_option"],
                "human_accepted": False,
                "formal_package_mutated": False,
            }
        )
    suggestions.sort(key=lambda row: (row["document_id"], row["decision_id"]))
    issues = [
        {"document_id": row["document_id"], "decision_id": row["decision_id"], "candidate_id": row["candidate_id"], "llm_status": row["llm_status"], "errors": row["python_validation_errors"]}
        for row in suggestions
        if row["llm_status"] != "llm_validated_provisional"
    ]
    ledger = cast(dict[str, int], _json(paths["ledger"])["cumulative_usage"])
    status_counts = Counter(row["llm_status"] for row in suggestions)
    decision_counts = Counter(row["llm_suggested_decision"] for row in suggestions)
    projection = {
        "version": f"{VERSION}-unlock-projection-v1",
        "potential_measurement_count": 52,
        "provider_review_target_count": sum(row["provider_disposition"] == "provider_required" for row in matrix),
        "deterministic_defer_count": sum(row["provider_disposition"] != "provider_required" for row in matrix),
        "provisional_unlock_upper_bound": sum(
            next(item["downstream_impacted_measurement_count"] for item in matrix if item["decision_id"] == row["decision_id"])
            for row in suggestions
            if row["llm_status"] == "llm_validated_provisional"
        ),
        "formal_entities_created": 0,
        "human_confirmation_required": True,
    }
    _write_jsonl(paths["output"] / "llm_review_suggestions.jsonl", suggestions)
    _write_jsonl(paths["output"] / "llm_review_issues.jsonl", issues)
    _write_json(paths["output"] / "dependency_unlock_projection.json", projection)
    report = {
        "version": VERSION,
        "status": "suggestions_complete_awaiting_human_review",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "provider_target_count": sum(row["provider_disposition"] == "provider_required" for row in matrix),
        "deterministic_defer_count": sum(row["provider_disposition"] != "provider_required" for row in matrix),
        "provider_batch_count": len(checkpoint["completed_batches"]) + len(checkpoint["failed_batches"]),
        "successful_batches": len(checkpoint["completed_batches"]),
        "failed_batches": len(checkpoint["failed_batches"]),
        "suggested_decision_counts": dict(decision_counts),
        "validator_status_counts": dict(status_counts),
        "cache_hits": checkpoint["cache_hits"],
        "transport_retry_count": checkpoint["transport_retry_count"],
        "structured_repair_count": 0,
        "usage_added": {key: ledger[key] - BASELINE[key] for key in BASELINE},
        "ledger_final": ledger,
        "provider_mock_fallback_ocr_added": [ledger["billable_calls"] - BASELINE["billable_calls"], 0, 0, 0],
        "formal_package_mutated": False,
        "human_columns_mutated": False,
        "dependency_unlock_projection": projection,
    }
    _write_json(paths["output"] / "llm_review_report.json", report)
    evidence_projection_by_id: dict[str, dict[str, Any]] = {}
    for target in cast(
        list[dict[str, Any]],
        json.loads((paths["output"] / "llm_review_targets.json").read_text()),
    ):
        for evidence in target.get("evidence_whitelist") or []:
            evidence_projection_by_id.setdefault(
                str(evidence["evidence_id"]), evidence
            )
    candidate_rows: dict[str, dict[str, Any]] = {}
    for document_id in DOCUMENTS:
        candidate_path = (
            paths["stage3a_docs"]
            / document_id
            / "revisions"
            / STAGE3A_REVISION
            / "active_artifacts/extraction_candidates.jsonl"
        )
        candidate_rows.update(
            {str(row["candidate_id"]): row for row in _jsonl(candidate_path)}
        )
    suggestion_by_decision = {row["decision_id"]: row for row in suggestions}
    review_rows: list[dict[str, Any]] = []
    for row in matrix:
        candidate = candidate_rows.get(str(row["candidate_id"])) or {}
        raw_payload = candidate.get("raw_payload") or {}
        suggestion = suggestion_by_decision[row["decision_id"]]
        suggestion_evidence = [
            evidence_projection_by_id[evidence_id]
            for evidence_id in suggestion["suggested_evidence_ids"]
            if evidence_id in evidence_projection_by_id
        ]
        review_rows.append(
            {
                **row,
                "canonical_field_code": candidate.get("canonical_field_code"),
                "raw_value": raw_payload.get("raw_value"),
                "raw_unit": raw_payload.get("raw_unit"),
                "table_id": candidate.get("table_id"),
                "header_path": candidate.get("header_path") or [],
                "evidence_ids": list(
                    dict.fromkeys(
                        [
                            *(candidate.get("evidence_ids") or []),
                            *(candidate.get("cell_evidence_ids") or []),
                            *(candidate.get("row_header_evidence_ids") or []),
                            *(candidate.get("column_header_evidence_ids") or []),
                        ]
                    )
                ),
                "candidate_evidence_count": len(
                    set(
                        [
                            *(candidate.get("evidence_ids") or []),
                            *(candidate.get("cell_evidence_ids") or []),
                            *(candidate.get("row_header_evidence_ids") or []),
                            *(candidate.get("column_header_evidence_ids") or []),
                        ]
                    )
                ),
                "source_quote": " | ".join(
                    str(item.get("exact_text") or "") for item in suggestion_evidence
                ),
                "canonical_locator": [
                    item.get("canonical_locator") or {} for item in suggestion_evidence
                ],
                "llm_status": suggestion["llm_status"],
                "llm_suggested_decision": suggestion[
                    "llm_suggested_decision"
                ],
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
                "evidence_projection": suggestion_evidence,
                "review_decision": "",
                "corrected_target_ids": "",
                "replacement_evidence_ids": "",
                "reviewer_comment": "",
            }
        )
    _write_json(
        paths["output"] / "workbook_suggestion_payload.json",
        {
            "version": f"{VERSION}-workbook-payload-v2",
            "matrix": matrix,
            "suggestions": suggestions,
            "review_rows": review_rows,
            "report": report,
        },
    )
    return report


def complete_workbooks(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    paths = _paths(settings)
    report = _json(paths["output"] / "llm_review_report.json")
    revision = f"{VERSION}-workbook-r6"
    delivery = (
        settings.project_root
        / "outputs/019f89bd-a2bb-77b2-95fe-eb10d43f6327"
        / revision
    )
    workbook_results: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        root = (
            settings.project_root
            / "data/real_data/literature/10_stage4b1/documents/real"
            / document_id
            / "revisions"
            / revision
        )
        validation = _json(root / "workbook_validation.json")
        workbook_path = root / f"{document_id}_stage4b1_suggestions.xlsx"
        delivery_path = delivery / workbook_path.name
        if not validation.get("valid"):
            raise ExpansionReviewError(f"{document_id} suggestion workbook invalid")
        if validation.get("output_workbook_sha256") != _sha(workbook_path):
            raise ExpansionReviewError(f"{document_id} suggestion workbook changed")
        if _sha(delivery_path) != _sha(workbook_path):
            raise ExpansionReviewError(f"{document_id} delivery workbook changed")
        workbook_results[document_id] = validation
    report["workbook_revision"] = revision
    report["workbooks"] = workbook_results
    report["artifact_validation"] = "valid"
    _write_json(paths["output"] / "llm_review_report.json", report)
    stable = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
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
        "request_set_sha256": _json(paths["output"] / "llm_review_request_plan.json")[
            "request_set_sha256"
        ],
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
    _write_json(paths["output"] / "artifact_manifest.json", manifest)
    before = {**stable, "artifact_manifest_sha256": _sha(paths["output"] / "artifact_manifest.json")}
    resumed = execute(project_root)
    after = {
        "ledger_sha256": _sha(paths["ledger"]),
        "routing_sha256": _sha(paths["routing"]),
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
    if not (proof["resumed"] and proof["provider_calls_added"] == 0 and proof["unchanged"]):
        raise ExpansionReviewError("Stage4B-1 resume proof failed")
    _write_json(paths["output"] / "resume_proof.json", proof)
    return {**report, "resume_proof": proof}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--complete-workbooks", action="store_true")
    args = parser.parse_args()
    result = (
        complete_workbooks(args.project_root.resolve())
        if args.complete_workbooks
        else plan(args.project_root.resolve())
        if args.plan_only
        else execute(args.project_root.resolve())
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
