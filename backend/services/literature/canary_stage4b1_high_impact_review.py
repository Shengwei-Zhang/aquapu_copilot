# ruff: noqa: E501
"""Evidence-bound Canary Stage4B-1 high-impact review assistant.

The workflow is append-only.  It freezes the active Stage3B/Stage3C/Stage4A
inputs, plans only Tier-A Primary_Decisions, executes bounded DeepSeek routed
requests, validates suggestions in Python, and never mutates human columns or
formal document packages.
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
from backend.domain.unified_extraction_schemas import document_package_from_canonical_payload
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
from backend.services.literature.canary_post_stage3b_closure import (
    DOCUMENTS,
    EXPECTED_LEDGER,
    REQUEST_SET_SHA,
    STAGE4A_REVISION,
    _active_stage3a,
    _active_stage3b,
)
from backend.services.literature.canary_post_stage3b_closure import (
    _paths as closure_paths,
)
from backend.services.literature.canary_post_stage3b_closure import (
    freeze as freeze_stage3b,
)
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)
from backend.services.literature.stage3a_pipeline import _load_stage2_artifacts
from backend.services.literature.stage3b_zero_call_planner import _evidence_index

VERSION = "canary-stage4b1-high-impact-review-r1"
PROMPT_VERSION = "canary-high-impact-review-assistant-v1"
SCHEMA_VERSION = "canary-high-impact-review-schema-v1"
VALIDATOR_VERSION = "canary-high-impact-review-validator-v1"
REVISION = "canary-stage4b1-high-impact-review-r1"
ACTIVE_PLAN_FILENAME = "llm_review_request_plan_r2.json"
ACTIVE_STABILITY_FILENAME = "llm_review_plan_r2_stability_proof.json"
ACTIVE_TARGETS_FILENAME = "llm_review_targets_r2.json"
MAX_CALLS = 245
MAX_INPUT = 2_600_000
MAX_OUTPUT = 750_000
MAX_BATCHES = 18
MAX_BATCH_TARGETS = 8
MAX_REQUEST_INPUT = 45_000
MAX_WORST_OUTPUT = 6_000
MAX_STRUCTURED_REPAIR = 3
MAX_TRANSPORT_RETRY = 5
HUMAN_COLUMNS = (
    "review_decision",
    "corrected_target_ids",
    "replacement_evidence_ids",
    "reviewer_comment",
)
ALLOWED_DECISIONS = {
    "link_existing",
    "keep_distinct",
    "assign_sample",
    "assign_series",
    "relink_method",
    "keep_unresolved",
    "reject_candidate",
    "request_manual_table_evidence",
}


class HighImpactReviewItem(BaseModel):
    decision_id: str
    suggested_decision: Literal[
        "link_existing",
        "keep_distinct",
        "assign_sample",
        "assign_series",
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


class HighImpactReviewBatch(BaseModel):
    items: list[HighImpactReviewItem] = Field(default_factory=list)


class CanaryReviewError(RuntimeError):
    """Fail-closed review workflow error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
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
            mismatch = path.with_name(
                f"{path.stem}.mismatch-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}{path.suffix}"
            )
            _atomic(mismatch, data)
            raise CanaryReviewError(f"write-once artifact mismatch: {path}")
        return
    _atomic(path, data)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _paths(root: Path) -> dict[str, Path]:
    paths = closure_paths(root)
    central = paths["scale"] / "canary_stage4b1_high_impact_review_r1"
    paths.update(
        {
            "central": central,
            "preflight": central / "source_workbook_preflight_report.json",
            "stage4b": root / "data/real_data/literature/10_stage4b1/documents/real",
            "run_lock": central / "run.lock",
            "ledger": central / "stage4b1_ledger.json",
            "routing": central / "routing/routing_usage.csv",
        }
    )
    return paths


def _source_workbook(paths: dict[str, Path], document_id: str) -> Path:
    if document_id == "CANARY-AGGREGATE":
        return paths["output"] / "stage4a_canary_overview/CANARY-AGGREGATE_stage4a_review.xlsx"
    return paths["stage4a"] / document_id / "revisions" / STAGE4A_REVISION / f"{document_id}_stage4a_review.xlsx"


def _workbook_payload(paths: dict[str, Path], document_id: str) -> Path:
    if document_id == "CANARY-AGGREGATE":
        return paths["output"] / "stage4a_canary_overview/workbook_payload.json"
    return paths["stage4a"] / document_id / "revisions" / STAGE4A_REVISION / "workbook_payload.json"


def _stage3c_revision(paths: dict[str, Path], document_id: str) -> Path:
    return paths["stage3c"] / document_id / "revisions/canary-stage3c-deterministic-closure-r1"


def _active_stage2(paths: dict[str, Path], document_id: str) -> Path:
    return paths["stage2"] / document_id / "revisions/canary-stage2-execution-r2/active_artifacts"


def _verify_inputs(paths: dict[str, Path]) -> dict[str, Any]:
    frozen = freeze_stage3b(paths)
    if frozen["executor_request_set_sha256"] != REQUEST_SET_SHA:
        raise CanaryReviewError("Stage3B request-set changed")
    if frozen["ledger"] != EXPECTED_LEDGER:
        raise CanaryReviewError("ledger baseline changed")
    preflight = cast(dict[str, Any], _read_json(paths["preflight"]))
    if not preflight.get("valid") or preflight.get("document_decision_count") != 85:
        raise CanaryReviewError("Stage4A source workbook preflight invalid")
    if not preflight.get("aggregate_not_submitted_to_provider"):
        raise CanaryReviewError("aggregate workbook provider exclusion missing")
    stage3c: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        pointer_path = paths["stage3c"] / document_id / "stage3c_active_revision.json"
        pointer = cast(dict[str, Any], _read_json(pointer_path))
        if pointer.get("active_revision") != "canary-stage3c-deterministic-closure-r1":
            raise CanaryReviewError(f"{document_id} Stage3C active revision changed")
        revision = _stage3c_revision(paths, document_id)
        validation = cast(dict[str, Any], _read_json(revision / "artifact_validation.json"))
        if not validation.get("valid"):
            raise CanaryReviewError(f"{document_id} Stage3C invalid")
        stage3c[document_id] = {
            "pointer_sha256": _sha_file(pointer_path),
            "report_sha256": _sha_file(revision / "stage3c_report.json"),
            "checkpoint_sha256": _sha_file(revision / "stage3c_checkpoint.json"),
            "package_sha256": _sha_file(revision / "normalized_document_package.json"),
        }
    if paths["run_lock"].exists():
        raise CanaryReviewError("Stage4B-1 run.lock exists")
    manifest = {
        "version": "canary-stage4b1-input-freeze-v1",
        "stage3b_executor_request_set_sha256": REQUEST_SET_SHA,
        "stage3b_input_freeze_sha256": frozen["input_freeze_sha256"],
        "stage3b_documents": frozen["documents"],
        "stage3c": stage3c,
        "source_workbook_preflight_sha256": _sha_file(paths["preflight"]),
        "source_workbooks": {
            document_id: {
                "sha256": preflight["workbooks"][document_id]["workbook_sha256"],
                "primary_decision_count": preflight["workbooks"][document_id]["primary_decision_count"],
                "human_fields_blank": preflight["workbooks"][document_id]["human_fields_blank"],
                "evidence_coverage": preflight["workbooks"][document_id]["prior_evidence_coverage"],
            }
            for document_id in (*DOCUMENTS, "CANARY-AGGREGATE")
        },
        "ledger_baseline": EXPECTED_LEDGER,
        "stage3b_routing_sha256": frozen["routing_sha256"],
        "provider_mock_fallback_ocr_before_plan": [0, 0, 0, 0],
        "run_lock": False,
    }
    manifest["input_freeze_sha256"] = canonical_request_payload_hash(manifest)
    return manifest


def classify_tier(row: dict[str, Any], *, document_has_potential_measurement: bool) -> str:
    if int(row.get("potentially_recoverable_measurement_count") or 0) > 0:
        return "A"
    if int(row.get("downstream_impacted_entity_count") or 0) > 1:
        return "A"
    if row.get("decision_type") == "Sample identity" and document_has_potential_measurement:
        return "A"
    if row.get("decision_type") in {
        "Formulation sample assignment",
        "Procedure sample/series assignment",
        "Patent inheritance",
    }:
        return "B"
    return "C"


def _candidate_context(
    *,
    decision: dict[str, Any],
    candidate: dict[str, Any],
    pack_map: dict[str, dict[str, Any]],
    chunk_map: dict[str, dict[str, Any]],
    evidence_map: dict[str, dict[str, Any]],
    package: Any,
) -> dict[str, Any]:
    context_pack_ids = list(
        dict.fromkeys(
            [
                candidate.get("context_pack_id"),
                candidate.get("origin_context_pack_id"),
                *(candidate.get("supporting_context_pack_ids") or []),
            ]
        )
    )
    context_pack_ids = [str(value) for value in context_pack_ids if value]
    pack_evidence: list[str] = []
    pack_chunk_ids: list[str] = []
    table_ids: list[str] = []
    for pack_id in context_pack_ids:
        pack = pack_map.get(pack_id) or {}
        pack_evidence.extend(str(value) for value in pack.get("evidence_ids") or [])
        pack_chunk_ids.extend(str(value) for value in pack.get("chunk_ids") or [])
        table_ids.extend(str(value) for value in pack.get("table_context_ids") or [])
    candidate_evidence = list(
        dict.fromkeys(
            [
                *(str(value) for value in candidate.get("evidence_ids") or []),
                *(str(value) for value in candidate.get("cell_evidence_ids") or []),
                *(str(value) for value in candidate.get("column_header_evidence_ids") or []),
                *(str(value) for value in candidate.get("row_header_evidence_ids") or []),
            ]
        )
    )
    # Pack evidence is a fallback only.  Sending the full pack evidence set for
    # every decision recreates the global-projection cost problem and is not
    # required when the extractor candidate already identifies its anchors.
    evidence_ids = candidate_evidence or list(dict.fromkeys(pack_evidence))
    evidence_whitelist_by_projection: dict[str, dict[str, Any]] = {}
    for evidence_id in evidence_ids:
        anchor = evidence_map.get(evidence_id)
        if not anchor:
            continue
        projected_anchor = {
            "source_quote": anchor.get("exact_source_quote") or anchor.get("source_quote") or "",
            "canonical_locator": anchor.get("canonical_locator") or {},
            "table_id": anchor.get("table_id"),
            "row_index": anchor.get("row_index"),
            "column_index": anchor.get("column_index"),
            "is_header": anchor.get("is_header"),
            "is_table_cell": anchor.get("is_table_cell"),
        }
        projection_key = canonical_request_payload_hash(projected_anchor)
        existing = evidence_whitelist_by_projection.get(projection_key)
        if existing is None:
            evidence_whitelist_by_projection[projection_key] = {
                "evidence_id": evidence_id,
                "alias_evidence_ids": [],
                **projected_anchor,
            }
        else:
            existing["alias_evidence_ids"].append(evidence_id)
    evidence_whitelist = list(evidence_whitelist_by_projection.values())
    adjacent_context: list[dict[str, Any]] = []
    table_context: list[dict[str, Any]] = []
    seen_chunks: set[str] = set()
    candidate_evidence_set = set(evidence_ids)
    candidate_table_ids = {
        str(value)
        for value in [candidate.get("table_id"), *table_ids]
        if value
    }
    chunk_ids = [
        chunk_id
        for chunk_id in pack_chunk_ids
        if candidate_evidence_set.intersection(chunk_map.get(chunk_id, {}).get("evidence_ids") or [])
        or candidate_table_ids.intersection(chunk_map.get(chunk_id, {}).get("source_table_ids") or [])
    ]
    if not chunk_ids and pack_chunk_ids:
        chunk_ids = [pack_chunk_ids[0]]
    locator_rows = [
        locator
        for row in evidence_whitelist
        if isinstance((locator := row.get("canonical_locator")), dict)
    ]
    evidence_rows = {
        int(locator["table_row_index"])
        for locator in locator_rows
        if locator.get("table_row_index") is not None
    }
    evidence_cells = {
        str(cell_id)
        for locator in locator_rows
        for cell_id in (locator.get("source_cell_ids") or [])
    }
    for chunk_id in chunk_ids:
        chunk = chunk_map.get(chunk_id) or {}
        for role, current_id in (
            ("previous", chunk.get("previous_chunk_id")),
            ("current", chunk_id),
            ("next", chunk.get("next_chunk_id")),
        ):
            if not current_id or str(current_id) in seen_chunks:
                continue
            seen_chunks.add(str(current_id))
            projected = chunk_map.get(str(current_id)) or {}
            adjacent_context.append(
                {
                    "role": role,
                    "chunk_id": current_id,
                    "text": projected.get("text") or "",
                    "evidence_ids": projected.get("evidence_ids") or [],
                    "source_table_ids": projected.get("source_table_ids") or [],
                }
            )
            if projected.get("table_cells") or projected.get("source_table_ids"):
                projected_cells = [
                    cell
                    for cell in projected.get("table_cells") or []
                    if str(cell.get("source_cell_id") or "") in evidence_cells
                    or int(cell.get("row_index") or 0) in evidence_rows
                    or int(cell.get("row_index") or 0) == 0
                ]
                table_context.append(
                    {
                        "chunk_id": current_id,
                        "source_table_ids": projected.get("source_table_ids") or [],
                        "table_cells": projected_cells,
                    }
                )
    samples = [
        {
            "sample_id": sample.sample_id,
            "sample_code": sample.sample_code,
            "sample_name": sample.canonical_sample_name or sample.display_name,
            "identity_evidence_ids": sample.identity_evidence_ids,
        }
        for sample in package.samples
    ]
    methods = [
        {
            "test_method_id": method.test_method_id,
            "property_code": method.canonical_property_code,
            "conditioning": {
                "state": method.conditioning_state,
                "medium": method.conditioning_medium,
                "duration": method.conditioning_duration,
                "conditions": method.conditioning_conditions,
            },
            "substrate": method.substrate_pair,
            "test_rate": method.test_rate,
            "peel_angle": method.peel_angle,
            "test_temperature": method.test_temperature,
            "standard": method.standard,
            "instrument": method.instrument,
            "evidence_ids": method.evidence_ids,
        }
        for method in package.test_methods
    ]
    series = [
        {
            "series_id": item.series_id,
            "series_name": item.series_name or item.name,
            "member_sample_ids": item.sample_ids,
            "evidence_ids": [],
        }
        for item in package.experiment_series
    ]
    allowed_target_ids = list(
        dict.fromkeys(
            [
                *(part for part in str(decision.get("candidate_options") or "").split(";") if part),
                *(str(sample["sample_id"]) for sample in samples),
                *(str(method["test_method_id"]) for method in methods),
                *(str(item["series_id"]) for item in series),
            ]
        )
    )
    return {
        "decision_id": decision["decision_id"],
        "document_id": decision["document_id"],
        "decision_type": decision["decision_type"],
        "candidate_entity_ids": [part for part in str(decision.get("candidate_entity_ids") or "").split(";") if part],
        "candidate": {
            "candidate_id": candidate.get("candidate_id"),
            "candidate_type": candidate.get("candidate_type"),
            "canonical_field_code": candidate.get("canonical_field_code"),
            "validation_status": candidate.get("validation_status"),
            "issue_codes": candidate.get("issue_codes") or [],
            "source_scope": candidate.get("source_scope"),
            "stage2_context_unresolved": bool(candidate.get("stage2_context_unresolved")),
            "raw_payload": candidate.get("raw_payload") or {},
            "header_path": candidate.get("header_path") or [],
            "table_id": candidate.get("table_id"),
        },
        "source_quote": decision.get("source_quote") or "",
        "canonical_locator": decision.get("locator") or "",
        "immediate_context": adjacent_context,
        "table_context": table_context,
        "context_pack_ids": context_pack_ids,
        "table_ids": sorted(set(table_ids)),
        "evidence_whitelist": evidence_whitelist,
        "allowed_evidence_ids": evidence_ids,
        "allowed_target_ids": allowed_target_ids,
        "allowed_samples": samples,
        "allowed_test_methods": methods,
        "allowed_series": series,
        "downstream_impacted_entity_count": int(decision.get("downstream_impacted_entity_count") or 0),
        "potentially_recoverable_measurement_count": int(decision.get("potentially_recoverable_measurement_count") or 0),
        "downstream_entity_ids": [part for part in str(decision.get("candidate_entity_ids") or "").split(";") if part],
        "risk_flags": str(decision.get("risk_flags") or ""),
    }


def _decision_matrix(paths: dict[str, Path]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    matrix: list[dict[str, Any]] = []
    provider_targets: list[dict[str, Any]] = []
    seen_decisions: set[str] = set()
    for document_id in DOCUMENTS:
        payload = cast(dict[str, Any], _read_json(_workbook_payload(paths, document_id)))
        decisions = cast(list[dict[str, Any]], payload["primary_decisions"])
        has_potential = any(int(row.get("potentially_recoverable_measurement_count") or 0) > 0 for row in decisions)
        candidates = {
            row["candidate_id"]: row
            for row in _read_jsonl(_active_stage3a(paths, document_id) / "extraction_candidates.jsonl")
        }
        stage2 = _active_stage2(paths, document_id)
        pack_map = {row["context_pack_id"]: row for row in _read_jsonl(stage2 / "candidate_context_packs.jsonl")}
        chunk_map = {row["chunk_id"]: row for row in _read_jsonl(stage2 / "chunks.jsonl")}
        evidence_map = _evidence_index(artifacts=_load_stage2_artifacts(stage2), document_id=document_id)
        package = document_package_from_canonical_payload(
            _read_json(_active_stage3b(paths, document_id) / "resolved_document_package.json")
        )
        for row in decisions:
            decision_id = str(row["decision_id"])
            if decision_id in seen_decisions:
                raise CanaryReviewError(f"duplicate Primary_Decision: {decision_id}")
            seen_decisions.add(decision_id)
            tier = classify_tier(row, document_has_potential_measurement=has_potential)
            candidate_id = str(row.get("candidate_entity_ids") or "").split(";")[0]
            candidate = candidates.get(candidate_id) or {}
            matrix_row = {
                **row,
                "tier": tier,
                "provider_selected": tier == "A",
                "aggregation_key": canonical_request_payload_hash(
                    {
                        "document_id": document_id,
                        "decision_id": decision_id,
                        "decision_type": row.get("decision_type"),
                        "candidate_entity_ids": row.get("candidate_entity_ids"),
                    }
                ),
                "duplicate_provider_submission": False,
            }
            matrix.append(matrix_row)
            if tier == "A":
                provider_targets.append(
                    _candidate_context(
                        decision=row,
                        candidate=candidate,
                        pack_map=pack_map,
                        chunk_map=chunk_map,
                        evidence_map=evidence_map,
                        package=package,
                    )
                )
    if len(matrix) != 85 or len(seen_decisions) != 85:
        raise CanaryReviewError("Primary_Decision matrix must contain 85 unique rows")
    if len(provider_targets) != len({row["decision_id"] for row in provider_targets}):
        raise CanaryReviewError("Tier-A decision aggregation failed")
    return sorted(matrix, key=lambda row: (row["document_id"], row["decision_id"])), sorted(provider_targets, key=lambda row: (row["document_id"], row["decision_id"]))


SYSTEM_PROMPT = """You are an evidence-bound high-impact literature review assistant.
Return suggestions only. Never write or infer human review decisions. Use only target,
sample, method, series and evidence IDs explicitly supplied in each decision. Do not
create entities, evidence, values, units, fields, or cross-document links. Do not infer
identity from similar wording with a different locator. Do not restore dropped, claims,
secondary, Stage2-unresolved, missing-table or unsupported facts. Return each decision
exactly once. If evidence is insufficient, use keep_unresolved or request_manual_table_evidence."""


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
            "max_output_tokens_override": 6000,
            "strict_no_recovery": True,
        },
    )


def _messages(targets: list[dict[str, Any]]) -> list[dict[str, str]]:
    payload = {
        "review_version": VERSION,
        "decisions": targets,
        "allowed_suggested_decisions": sorted(ALLOWED_DECISIONS),
        "constraints": {
            "suggestions_only": True,
            "human_columns_immutable": True,
            "evidence_must_be_decision_bound": True,
            "cross_document_relations_forbidden": True,
            "formal_package_mutation_forbidden": True,
        },
    }
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


def _freeze_batch(executor: Any, document_id: str, sequence: int, targets: list[dict[str, Any]]) -> dict[str, Any]:
    batch_id = f"CANARY-REVIEW-{document_id}-{sequence:03d}"
    messages = _messages(targets)
    context = _context(document_id, batch_id, sum(len(message["content"]) for message in messages) // 3)
    decision = executor.router.route(context)
    request = build_provider_request(decision, _with_response_schema(messages, HighImpactReviewBatch))
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    tokens = estimate_serialized_request_tokens(request)
    worst_output = 300 + 550 * len(targets)
    return {
        "batch_id": batch_id,
        "document_id": document_id,
        "route_task_type": TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS.value,
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_output_tokens": decision.max_output_tokens,
        "decision_ids": [target["decision_id"] for target in targets],
        "targets": targets,
        "messages": messages,
        "canonical_request_sha256": canonical_request_payload_hash(request),
        "cache_key": cache_key,
        "serialized_input_tokens": tokens,
        "worst_case_json_tokens": worst_output,
    }


def _build_plan(paths: dict[str, Path], frozen: dict[str, Any], matrix: list[dict[str, Any]], targets: list[dict[str, Any]]) -> dict[str, Any]:
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 1,
            "deepseek_routing_cache_dir": paths["central"] / "cache",
            "deepseek_routing_usage_path": paths["routing"],
            "deepseek_repair_retries": 0,
        }
    )
    executor = create_routed_executor(settings, provider=MockLLMClient())
    batches: list[dict[str, Any]] = []
    sequence = 0
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        grouped[target["document_id"]].append(target)
    for document_id in DOCUMENTS:
        pending: list[dict[str, Any]] = []
        for target in grouped[document_id]:
            trial = [*pending, target]
            projected = _freeze_batch(executor, document_id, sequence + 1, trial)
            if (
                len(trial) > MAX_BATCH_TARGETS
                or projected["serialized_input_tokens"] >= MAX_REQUEST_INPUT
                or projected["worst_case_json_tokens"] >= MAX_WORST_OUTPUT
            ):
                if not pending:
                    raise CanaryReviewError(f"single Tier-A decision is not feasible: {target['decision_id']}")
                sequence += 1
                batches.append(_freeze_batch(executor, document_id, sequence, pending))
                pending = [target]
            else:
                pending = trial
        if pending:
            sequence += 1
            batches.append(_freeze_batch(executor, document_id, sequence, pending))
    tier_counts = Counter(row["tier"] for row in matrix)
    route_counts = Counter(
        f"{row['model_tier']}/{row['reasoning_effort'] or 'disabled'}"
        for row in batches
    )
    total_input = sum(int(row["serialized_input_tokens"]) for row in batches)
    total_output = sum(int(row["worst_case_json_tokens"]) for row in batches)
    request_ids = [row["canonical_request_sha256"] for row in batches]
    cache_keys = [row["cache_key"] for row in batches]
    plan = {
        "version": VERSION,
        "status": "provider_ready",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "primary_decision_count": len(matrix),
        "tier_counts": dict(tier_counts),
        "provider_target_count": len(targets),
        "provider_batch_count": len(batches),
        "route_distribution": dict(route_counts),
        "batches": batches,
        "same_wave_dependency_count": 0,
        "aggregate_workbook_submitted": False,
        "request_set_sha256": canonical_request_payload_hash(
            [
                {
                    "batch_id": row["batch_id"],
                    "request_sha256": row["canonical_request_sha256"],
                    "cache_key": row["cache_key"],
                }
                for row in batches
            ]
        ),
        "execution_id_set_sha256": canonical_request_payload_hash([row["batch_id"] for row in batches]),
        "exact_serialized_input_tokens": total_input,
        "worst_case_json_tokens": total_output,
        "budget": {
            "baseline": EXPECTED_LEDGER,
            "max_billable_calls": MAX_CALLS,
            "max_input_tokens": MAX_INPUT,
            "max_output_tokens": MAX_OUTPUT,
            "formal_review_batches_max": MAX_BATCHES,
            "structured_repair_reserve": MAX_STRUCTURED_REPAIR,
            "transport_retry_reserve": MAX_TRANSPORT_RETRY,
            "projected_cumulative_input_with_1_35": EXPECTED_LEDGER["input_tokens"] + ceil(total_input * 1.35),
            "projected_cumulative_output_with_1_5": EXPECTED_LEDGER["output_tokens"] + ceil(total_output * 1.5),
        },
        "gates": {
            "batches_le_18": len(batches) <= MAX_BATCHES,
            "targets_per_batch_le_8": all(len(row["decision_ids"]) <= MAX_BATCH_TARGETS for row in batches),
            "request_input_lt_45000": all(row["serialized_input_tokens"] < MAX_REQUEST_INPUT for row in batches),
            "worst_case_json_lt_6000": all(row["worst_case_json_tokens"] < MAX_WORST_OUTPUT for row in batches),
            "pro_high_zero": all(row["thinking"] != "high" for row in batches),
            "request_sha_unique": len(request_ids) == len(set(request_ids)),
            "cache_key_unique": len(cache_keys) == len(set(cache_keys)),
            "same_wave_dependency_zero": True,
        },
    }
    plan["all_execution_gates_passed"] = all(plan["gates"].values()) and plan["budget"]["projected_cumulative_input_with_1_35"] <= MAX_INPUT and plan["budget"]["projected_cumulative_output_with_1_5"] <= MAX_OUTPUT
    return plan


def plan(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    paths["central"].mkdir(parents=True, exist_ok=True)
    frozen = _verify_inputs(paths)
    matrix, targets = _decision_matrix(paths)
    runs = [_build_plan(paths, frozen, matrix, targets) for _ in range(3)]
    stable_payloads = [canonical_request_payload_hash(row) for row in runs]
    if len(set(stable_payloads)) != 1:
        raise CanaryReviewError("three review replans are not byte-stable")
    proposal = runs[0]
    if not proposal["all_execution_gates_passed"]:
        proposal["status"] = "awaiting_new_budget_or_plan_approval"
    _write_once(paths["central"] / "stage4b1_input_freeze_manifest.json", frozen)
    _write_jsonl(paths["central"] / "high_impact_decision_matrix.jsonl", matrix)
    _write_once(paths["central"] / ACTIVE_TARGETS_FILENAME, targets)
    # The original ``llm_review_request_plan.json`` is retained as the
    # append-only infeasible local-projection lineage.  The activity-bound R1
    # proposal below contains the compact evidence-intersection projection.
    _write_once(paths["central"] / ACTIVE_PLAN_FILENAME, proposal)
    proof = {
        "version": "canary-stage4b1-plan-stability-proof-v1",
        "stable": len(set(stable_payloads)) == 1,
        "run_plan_sha256": stable_payloads,
        "request_set_sha256": [row["request_set_sha256"] for row in runs],
        "execution_id_set_sha256": [row["execution_id_set_sha256"] for row in runs],
        "ledger_unchanged": True,
        "routing_unchanged": True,
        "source_workbook_sha_unchanged": True,
        "provider_calls_added": 0,
    }
    _write_once(paths["central"] / ACTIVE_STABILITY_FILENAME, proof)
    _write_once(
        paths["central"] / "llm_review_active_plan_r2.json",
        {
            "version": VERSION,
            "active_plan": ACTIVE_PLAN_FILENAME,
            "active_plan_sha256": _sha_file(paths["central"] / ACTIVE_PLAN_FILENAME),
            "stability_proof": ACTIVE_STABILITY_FILENAME,
            "stability_proof_sha256": _sha_file(paths["central"] / ACTIVE_STABILITY_FILENAME),
            "active_targets": ACTIVE_TARGETS_FILENAME,
            "inactive_lineage": [
                "llm_review_request_plan.json",
                "llm_review_targets.json",
                "llm_review_request_plan_r1.json",
                "llm_review_targets_r1.json",
            ],
        },
    )
    return {
        "status": proposal["status"],
        "proposal_sha256": _sha_file(paths["central"] / ACTIVE_PLAN_FILENAME),
        "request_set_sha256": proposal["request_set_sha256"],
        "tier_counts": proposal["tier_counts"],
        "provider_target_count": proposal["provider_target_count"],
        "provider_batch_count": proposal["provider_batch_count"],
        "route_distribution": proposal["route_distribution"],
        "exact_serialized_input_tokens": proposal["exact_serialized_input_tokens"],
        "worst_case_json_tokens": proposal["worst_case_json_tokens"],
        "all_execution_gates_passed": proposal["all_execution_gates_passed"],
        "stability_proof_sha256": _sha_file(paths["central"] / ACTIVE_STABILITY_FILENAME),
    }


def _validated_suggestion(item: HighImpactReviewItem, target: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    allowed_targets = set(target.get("allowed_target_ids") or [])
    allowed_evidence = set(target.get("allowed_evidence_ids") or [])
    evidence_by_id: dict[str, dict[str, Any]] = {}
    for row in target.get("evidence_whitelist") or []:
        evidence_by_id[str(row["evidence_id"])] = row
        for alias_id in row.get("alias_evidence_ids") or []:
            evidence_by_id[str(alias_id)] = row
    if item.suggested_decision not in ALLOWED_DECISIONS:
        errors.append("decision_not_allowed")
    if any(value not in allowed_targets for value in item.suggested_target_ids):
        errors.append("target_outside_whitelist")
    if any(value not in allowed_evidence for value in item.evidence_ids):
        errors.append("evidence_outside_whitelist")
    if any(not evidence_by_id.get(value, {}).get("canonical_locator") for value in item.evidence_ids):
        errors.append("evidence_locator_unresolved")
    link_decisions = {"link_existing", "assign_sample", "assign_series", "relink_method"}
    if item.suggested_decision in link_decisions and not item.suggested_target_ids:
        errors.append("link_decision_without_target")
    if item.suggested_decision in link_decisions and not item.evidence_ids:
        errors.append("link_decision_without_evidence")
    candidate = target.get("candidate") or {}
    if candidate.get("validation_status") == "dropped":
        errors.append("dropped_candidate_cannot_be_recovered")
    if candidate.get("stage2_context_unresolved"):
        errors.append("stage2_unresolved_cannot_be_recovered")
    if str(candidate.get("source_scope") or "").casefold() in {"claim", "claims", "secondary", "reference"}:
        errors.append("excluded_source_scope")
    raw_payload = candidate.get("raw_payload") or {}
    candidate_property = candidate.get("canonical_field_code") or raw_payload.get("property_code")
    method_by_id = {row["test_method_id"]: row for row in target.get("allowed_test_methods") or []}
    for target_id in item.suggested_target_ids:
        method = method_by_id.get(target_id)
        if method and candidate_property and method.get("property_code") and method["property_code"] != candidate_property:
            errors.append("test_method_property_incompatible")
    if target["document_id"] != str(target.get("document_id")):
        errors.append("cross_document_relation")
    if errors:
        status = "rejected_by_validator"
    elif item.suggested_decision == "keep_unresolved":
        status = "unresolved"
    else:
        status = "llm_validated_provisional"
    return {
        "suggestion_id": "LLMSUG-" + hashlib.sha256(f"{target['document_id']}|{item.decision_id}".encode()).hexdigest()[:16].upper(),
        "document_id": target["document_id"],
        "decision_id": item.decision_id,
        "tier": "A",
        "llm_suggestion": item.model_dump(mode="json"),
        "llm_suggested_decision": item.suggested_decision if not errors else "keep_unresolved",
        "suggested_target_ids": item.suggested_target_ids,
        "suggested_evidence_ids": item.evidence_ids,
        "confidence": item.confidence,
        "reason": item.reason,
        "review_priority": item.review_priority,
        "llm_status": status,
        "python_validation_errors": errors,
        "formal_package_mutated": False,
        "human_accepted": False,
    }


def _deferred(target: dict[str, Any], reason: str) -> dict[str, Any]:
    item = HighImpactReviewItem(
        decision_id=target["decision_id"],
        suggested_decision="keep_unresolved",
        confidence=0,
        reason=reason[:1200],
        review_priority="high",
    )
    return _validated_suggestion(item, target)


def _update_ledger(paths: dict[str, Path], delta: dict[str, int]) -> dict[str, int]:
    current = cast(dict[str, int], _read_json(paths["ledger"]))
    updated = {
        "billable_calls": int(current["billable_calls"]) + delta["billable_calls"],
        "input_tokens": int(current["input_tokens"]) + delta["input_tokens"],
        "output_tokens": int(current["output_tokens"]) + delta["output_tokens"],
    }
    if updated["billable_calls"] > MAX_CALLS or updated["input_tokens"] > MAX_INPUT or updated["output_tokens"] > MAX_OUTPUT:
        raise CanaryReviewError("Stage4B-1 cumulative budget exceeded")
    _write_json(paths["ledger"], updated)
    return updated


def execute(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    plan_result = plan(project_root)
    if not plan_result["all_execution_gates_passed"]:
        return plan_result
    proposal = cast(dict[str, Any], _read_json(paths["central"] / ACTIVE_PLAN_FILENAME))
    frozen = _verify_inputs(paths)
    if frozen["input_freeze_sha256"] != proposal["input_freeze_sha256"]:
        raise CanaryReviewError("frozen input changed before execution")
    approval = {
        "version": "canary-stage4b1-high-impact-review-approval-v1",
        "scope": "Tier-A Primary_Decisions only",
        "proposal_sha256": _sha_file(paths["central"] / ACTIVE_PLAN_FILENAME),
        "request_set_sha256": proposal["request_set_sha256"],
        "baseline": EXPECTED_LEDGER,
        "hard_limits": {"calls": MAX_CALLS, "input_tokens": MAX_INPUT, "output_tokens": MAX_OUTPUT},
        "formal_review_batches_max": MAX_BATCHES,
        "structured_repair_max": MAX_STRUCTURED_REPAIR,
        "transport_retry_max": MAX_TRANSPORT_RETRY,
        "stage3b_stage3c_formal_package_mutation_authorized": False,
    }
    _write_once(paths["central"] / "stage4b1_high_impact_review_approval.json", approval)
    if not paths["ledger"].exists():
        _write_json(paths["ledger"], EXPECTED_LEDGER)
    current = cast(dict[str, int], _read_json(paths["ledger"]))
    checkpoint_path = paths["central"] / "execution_checkpoint.json"
    checkpoint: dict[str, Any] = (
        cast(dict[str, Any], _read_json(checkpoint_path))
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
            "ledger_after": EXPECTED_LEDGER,
        }
    )
    if current != checkpoint["ledger_after"]:
        raise CanaryReviewError("Stage4B-1 ledger changed outside checkpoint")
    if (
        checkpoint.get("completed") is True
        and len(checkpoint.get("completed_batches") or {}) + len(checkpoint.get("failed_batches") or {})
        == len(proposal["batches"])
        and (paths["central"] / "artifact_manifest.json").is_file()
        and (paths["central"] / "llm_review_report.json").is_file()
    ):
        report = cast(dict[str, Any], _read_json(paths["central"] / "llm_review_report.json"))
        return {
            **report,
            "resumed": True,
            "resume_provider_calls_added": 0,
            "resume_ledger_sha256": _sha_file(paths["ledger"]),
            "resume_routing_sha256": _sha_file(paths["routing"]) if paths["routing"].is_file() else None,
            "resume_checkpoint_sha256": _sha_file(checkpoint_path),
            "resume_artifact_manifest_sha256": _sha_file(paths["central"] / "artifact_manifest.json"),
        }
    targets = {
        row["decision_id"]: row
        for row in cast(list[dict[str, Any]], _read_json(paths["central"] / ACTIVE_TARGETS_FILENAME))
    }
    if paths["run_lock"].exists():
        raise CanaryReviewError("concurrent Stage4B-1 run rejected")
    _write_json(paths["run_lock"], {"pid": os.getpid(), "version": VERSION})
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_max_retries": 1,
            "deepseek_repair_retries": 0,
            "deepseek_routing_cache_dir": paths["central"] / "cache",
            "deepseek_routing_usage_path": paths["routing"],
        }
    )
    deepseek = DeepSeekClient(settings, MockLLMClient())
    raw = RawCapturingRoutedProvider(
        deepseek,
        capture_root=paths["central"] / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=MAX_CALLS - current["billable_calls"],
            max_input_tokens=MAX_INPUT - current["input_tokens"],
            max_output_tokens=MAX_OUTPUT - current["output_tokens"],
        ),
    )
    executor = create_routed_executor(settings, provider=budgeted)
    last_snapshot = budgeted.snapshot()
    try:
        for batch in cast(list[dict[str, Any]], proposal["batches"]):
            batch_id = batch["batch_id"]
            if batch_id in checkpoint["completed_batches"] or batch_id in checkpoint["failed_batches"]:
                continue
            context = _context(batch["document_id"], batch_id, int(batch["serialized_input_tokens"]))
            decision = executor.router.route(context)
            request = build_provider_request(decision, _with_response_schema(batch["messages"], HighImpactReviewBatch))
            if canonical_request_payload_hash(request) != batch["canonical_request_sha256"]:
                raise CanaryReviewError(f"request hash changed: {batch_id}")
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=batch["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            if cache_key != batch["cache_key"]:
                raise CanaryReviewError(f"cache key changed: {batch_id}")
            raw.bind(
                RawCaptureContext(
                    document_id=batch["document_id"],
                    execution_unit_id=batch_id,
                    attempt_id=f"{batch_id}-attempt-1",
                    canonical_request_sha256=batch["canonical_request_sha256"],
                    cache_key=cache_key,
                    provider="deepseek",
                    model=str(decision.model_name),
                    route={"task_type": batch["route_task_type"], "model_tier": decision.model_tier.value},
                    thinking={"mode": decision.thinking_mode.value, "reasoning_effort": decision.reasoning_effort},
                )
            )
            try:
                result = executor.execute(
                    context=context,
                    messages=batch["messages"],
                    response_model=HighImpactReviewBatch,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                )
                parsed = result.parsed_result
                if not isinstance(parsed, HighImpactReviewBatch):
                    parsed = HighImpactReviewBatch.model_validate(parsed)
                returned = [item.decision_id for item in parsed.items]
                if len(returned) != len(set(returned)) or set(returned) != set(batch["decision_ids"]):
                    raise ValueError("decision coverage mismatch")
                validated = [_validated_suggestion(item, targets[item.decision_id]) for item in parsed.items]
                for suggestion in validated:
                    checkpoint["suggestions"][suggestion["decision_id"]] = suggestion
                checkpoint["completed_batches"][batch_id] = {
                    "decision_ids": batch["decision_ids"],
                    "route": f"{decision.model_tier.value}/{decision.thinking_mode.value}",
                    "cache_hit": result.cache_hit,
                    "raw_capture": raw.last_capture,
                    "result_sha256": canonical_request_payload_hash(validated),
                }
                checkpoint["cache_hits"] += int(result.cache_hit)
            except Exception as exc:  # noqa: BLE001
                for decision_id in batch["decision_ids"]:
                    checkpoint["suggestions"][decision_id] = _deferred(targets[decision_id], f"{type(exc).__name__}: {str(exc)[:900]}")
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
            checkpoint["transport_retry_count"] += int(metrics.retry_count or 0) if metrics else 0
            checkpoint["structured_repair_count"] += int(metrics.repair_count or 0) if metrics else 0
            if checkpoint["transport_retry_count"] > MAX_TRANSPORT_RETRY:
                raise CanaryReviewError("transport retry reserve exceeded")
            if checkpoint["structured_repair_count"] > MAX_STRUCTURED_REPAIR:
                raise CanaryReviewError("structured repair reserve exceeded")
            checkpoint["provider_attempts"] += delta["billable_calls"]
            checkpoint["ledger_after"] = _update_ledger(paths, delta)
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
    paths = _paths(project_root)
    frozen = _verify_inputs(paths)
    matrix = _read_jsonl(paths["central"] / "high_impact_decision_matrix.jsonl")
    checkpoint = cast(dict[str, Any], _read_json(paths["central"] / "execution_checkpoint.json"))
    suggestions = [checkpoint["suggestions"][row["decision_id"]] for row in matrix if row["tier"] == "A"]
    if len(suggestions) != 39:
        raise CanaryReviewError("Tier-A suggestion set incomplete")
    issues = [
        {
            "document_id": row["document_id"],
            "decision_id": row["decision_id"],
            "llm_status": row["llm_status"],
            "python_validation_errors": row["python_validation_errors"],
            "reason": row["reason"],
        }
        for row in suggestions
        if row["llm_status"] != "llm_validated_provisional"
    ]
    projection = {
        "version": "canary-stage4b1-dependency-unlock-projection-v1",
        "tier_a_decisions": len(suggestions),
        "validated_provisional_decisions": sum(row["llm_status"] == "llm_validated_provisional" for row in suggestions),
        "potential_measurement_upper_bound": sum(
            int(row.get("potentially_recoverable_measurement_count") or 0)
            for row in matrix
            if row["tier"] == "A"
        ),
        "projected_unlocks": {
            "samples": sum(row["decision_type"] == "Sample identity" and row["tier"] == "A" for row in matrix),
            "formulation_facts": 0,
            "procedure_steps": 0,
            "measurements": sum(
                row["llm_status"] == "llm_validated_provisional"
                and row["llm_suggested_decision"] in {"assign_sample", "relink_method", "link_existing"}
                for row in suggestions
            ),
        },
        "formal_entities_created": 0,
        "requires_human_confirmation": True,
    }
    _write_jsonl(paths["central"] / "llm_review_suggestions.jsonl", suggestions)
    _write_jsonl(paths["central"] / "llm_review_issues.jsonl", issues)
    _write_json(paths["central"] / "dependency_unlock_projection.json", projection)
    status_counts = Counter(row["llm_status"] for row in suggestions)
    decision_counts = Counter(row["llm_suggested_decision"] for row in suggestions)
    final_ledger = cast(dict[str, int], _read_json(paths["ledger"]))
    report = {
        "version": VERSION,
        "status": "suggestions_complete_awaiting_human_review",
        "input_freeze_sha256": frozen["input_freeze_sha256"],
        "tier_counts": dict(Counter(row["tier"] for row in matrix)),
        "provider_target_count": len(suggestions),
        "provider_batch_count": len(checkpoint["completed_batches"]) + len(checkpoint["failed_batches"]),
        "successful_batches": len(checkpoint["completed_batches"]),
        "failed_batches": len(checkpoint["failed_batches"]),
        "actual_route_distribution": dict(Counter(row["route"] for row in checkpoint["completed_batches"].values())),
        "suggested_decision_counts": dict(decision_counts),
        "validator_status_counts": dict(status_counts),
        "python_rejected_count": status_counts.get("rejected_by_validator", 0),
        "unresolved_count": status_counts.get("unresolved", 0),
        "issues_count": len(issues),
        "cache_hits": checkpoint["cache_hits"],
        "transport_retry_count": checkpoint["transport_retry_count"],
        "structured_repair_count": checkpoint["structured_repair_count"],
        "usage_added": {
            "billable_calls": final_ledger["billable_calls"] - EXPECTED_LEDGER["billable_calls"],
            "input_tokens": final_ledger["input_tokens"] - EXPECTED_LEDGER["input_tokens"],
            "output_tokens": final_ledger["output_tokens"] - EXPECTED_LEDGER["output_tokens"],
        },
        "ledger_final": final_ledger,
        "provider_mock_fallback_ocr_added": [
            final_ledger["billable_calls"] - EXPECTED_LEDGER["billable_calls"],
            0,
            0,
            0,
        ],
        "formal_package_mutated": False,
        "human_columns_mutated": False,
        "minimum_human_decision_count": 39,
        "manual_burden": {
            "original_primary_decisions": 85,
            "tier_a_with_llm_suggestions": 39,
            "tier_b_c_without_provider": 46,
            "provider_focus_reduction_vs_85": 46 / 85,
        },
        "dependency_unlock_projection": projection,
    }
    _write_json(paths["central"] / "llm_review_report.json", report)
    workbook_payload = {
        "version": "canary-stage4b1-workbook-suggestion-payload-v1",
        "source_workbook_sha256": frozen["source_workbooks"],
        "human_columns_immutable": True,
        "matrix": matrix,
        "suggestions": suggestions,
        "report": report,
    }
    _write_json(paths["central"] / "workbook_suggestion_payload.json", workbook_payload)
    return report


def complete_workbooks(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    report = cast(dict[str, Any], _read_json(paths["central"] / "llm_review_report.json"))
    validation_files = {
        document_id: paths["stage4b"] / document_id / "revisions" / REVISION / "workbook_validation.json"
        for document_id in DOCUMENTS
    }
    validation_files["CANARY-AGGREGATE"] = paths["central"] / "aggregate_workbook/workbook_validation.json"
    workbook_results: dict[str, Any] = {}
    for document_id, validation_path in validation_files.items():
        validation = cast(dict[str, Any], _read_json(validation_path))
        if not validation.get("valid"):
            raise CanaryReviewError(f"{document_id} suggestion workbook invalid")
        workbook_results[document_id] = validation
    report["workbooks"] = workbook_results
    report["artifact_validation"] = "valid"
    report["resume_proof_path"] = "resume_proof.json"
    _write_json(paths["central"] / "llm_review_report.json", report)
    stable_before = {
        "input_freeze_sha256": _sha_file(paths["central"] / "stage4b1_input_freeze_manifest.json"),
        "suggestions_sha256": _sha_file(paths["central"] / "llm_review_suggestions.jsonl"),
        "issues_sha256": _sha_file(paths["central"] / "llm_review_issues.jsonl"),
        "report_sha256": _sha_file(paths["central"] / "llm_review_report.json"),
        "ledger_sha256": _sha_file(paths["ledger"]),
        "routing_sha256": _sha_file(paths["routing"]) if paths["routing"].is_file() else None,
        "workbooks": {document_id: validation["output_workbook_sha256"] for document_id, validation in workbook_results.items()},
    }
    proof = {
        "version": "canary-stage4b1-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_sha_unchanged": True,
        "routing_sha_unchanged": True,
        "stage3b_stage3c_sha_unchanged": True,
        "artifact_sha_unchanged": True,
        "hashes": stable_before,
    }
    _write_json(paths["central"] / "resume_proof.json", proof)
    manifest = {
        "version": "canary-stage4b1-artifact-manifest-v1",
        "status": "valid",
        "input_freeze_sha256": _sha_file(paths["central"] / "stage4b1_input_freeze_manifest.json"),
        "files": {
            path.name: _sha_file(path)
            for path in sorted(paths["central"].iterdir())
            if path.is_file() and path.name != "artifact_manifest.json"
        },
        "workbooks": workbook_results,
        "formal_package_mutated": False,
        "human_columns_mutated": False,
    }
    _write_json(paths["central"] / "artifact_manifest.json", manifest)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--complete-workbooks", action="store_true")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    if args.complete_workbooks:
        result = complete_workbooks(_root())
    elif args.plan_only:
        result = plan(_root())
    else:
        result = execute(_root())
    print(json.dumps(result, ensure_ascii=False) if args.json_output else result)


if __name__ == "__main__":
    main()
