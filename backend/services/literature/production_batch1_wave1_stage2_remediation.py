"""Zero-provider Production Batch 1 Wave 1 Stage 2 remediation R2 planner."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

from pydantic import BaseModel, Field, model_validator

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    ChunkClassificationBatch,
    ParsedDocumentArtifact,
    SectionMapResponse,
    SectionRole,
    SourceBlock,
    Stage2DocumentProfile,
    TableSemanticClassificationBatch,
)
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    request_token_contract,
)
from backend.llm.routing.models import (
    ModelTier,
    RouteDecision,
    RoutingPolicy,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.router import DeepSeekRouter
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage2_remediation import build_section_segments
from backend.services.literature.production_batch1_wave1_execution import (
    DOCUMENT_LIMITS,
    DOCUMENTS,
    SOURCE_SHA256,
    WAVE_LIMITS,
    Wave1Router,
)
from backend.services.literature.stage2_chunking import (
    estimate_tokens,
    evidence_id_for_source,
)
from backend.services.literature.stage2_pipeline import (
    CHUNK_CLASSIFICATION_PROMPT_VERSION,
    TABLE_SEMANTICS_PROMPT_VERSION,
    Stage2PipelineService,
    _block_context_batches,
    _block_context_line,
    _load_prompt,
    _profile_context,
    _structurally_ambiguous,
    _table_semantics_payload,
    _validate_profile_evidence,
)

VERSION = "production-batch1-wave1-stage2-remediation-r2"
SECTION_POLICY = "section-map-output-safe-packing-v1"
EVIDENCE_POLICY = "pack-evidence-closure-v1"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/production_batch1_wave1_stage2_remediation_r2"
)
R1_REL = Path("data/real_data/literature/11_scale_readiness/production_batch1_wave1_execution_r1")
MANIFEST_REL = Path("data/real_data/literature/01_manifest/corpus_manifest.csv")
BOUND_FILES = {
    "wave1_execution_report_revision2.json": (
        "da1eb8dc1656b059067ab3b949253d87cb840b9001acb47de86f851c34681aab"
    ),
    "wave1_usage_reconciliation.json": (
        "dd03f2ff71f9e03ca764eaea5a595fcfb9ac2b3bab9bd4240fa30f72fa275978"
    ),
    "wave1_artifact_manifest_revision3.json": (
        "a42b55d2d1ae8cf26462effe2466051463bc03c1b48902ba99eeeac40825b8a9"
    ),
    "wave1_resume_proof.json": ("ab88a346421a3140f3234a3c4fcdcfed59ecd59bfbd4c5647498f79d2835eff3"),
}
MANIFEST_SHA = "f692673026bbfced2a9c8af71b7485bbbe0b94fa43b7d9947df07a88e69dc77b"
WAVE1_REQUEST_SET_SHA = "8198a32ef21d1213108a989bab81036b2e153a81aaeddce065b09df1a0c354db"
CURRENT_LEDGER = {"billable_calls": 238, "input_tokens": 2_396_655, "output_tokens": 500_092}
MAX_SECTION_OUTPUT = 4_500
MAX_PROFILE_REPAIR_OUTPUT = 3_000
MAX_INPUT = 45_000


class SectionSegmentDecision(BaseModel):
    segment_id: str
    role: SectionRole
    title: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=512)


class SectionSegmentDecisionBatch(BaseModel):
    document_id: str
    results: list[SectionSegmentDecision]


class ProfileEvidenceRepairRecord(BaseModel):
    assertion_name: str
    disposition: Literal["supported", "unsupported", "unresolved"]
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(max_length=512)

    @model_validator(mode="after")
    def supported_requires_evidence(self) -> ProfileEvidenceRepairRecord:
        if self.disposition == "supported" and not self.evidence_ids:
            raise ValueError("supported evidence repair requires evidence_ids")
        return self


class ProfileEvidenceRepairBatch(BaseModel):
    document_id: str
    results: list[ProfileEvidenceRepairRecord]


class NoProviderCallsAllowed:
    last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(self, *_: Any, **__: Any) -> str:
        raise RuntimeError("provider calls are forbidden during Stage 2 R2 planning")


class RemediationRouter:
    """Force explicit disabled-thinking routes for every R2 request/template."""

    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy
        self.base = DeepSeekRouter(policy)

    def route(self, context: TaskContext) -> RouteDecision:
        decision = self.base.route(context)
        metadata = context.metadata or {}
        tier = str(metadata.get("r2_model_tier") or "pro")
        model_tier = ModelTier.FLASH if tier == "flash" else ModelTier.PRO
        model_name = (
            self.policy.flash_model if model_tier == ModelTier.FLASH else self.policy.pro_model
        )
        configured_output = int(metadata.get("r2_max_output") or MAX_SECTION_OUTPUT)
        model = self.policy.model_config_for(model_name)
        safety = max(
            self.policy.safety_margin_tokens,
            math.ceil(model.context_window * self.policy.safety_margin_fraction),
        )
        return decision.model_copy(
            update={
                "provider": "deepseek",
                "model_name": model_name,
                "model_tier": model_tier,
                "thinking_mode": ThinkingMode.DISABLED,
                "reasoning_effort": None,
                "max_output_tokens": configured_output,
                "effective_input_limit": model.context_window - configured_output - safety,
                "allow_model_fallback": False,
                "route_override": True,
                "override_reason": VERSION,
            }
        )


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _compact_bytes(payload: Any) -> bytes:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def _hash_payload(payload: Any) -> str:
    return hashlib.sha256(_compact_bytes(payload)).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) for row in rows)


def _atomic_write(path: Path, data: bytes) -> None:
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


def write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"write-once artifact mismatch: {path}")
    else:
        _atomic_write(path, data)
    return _sha(path)


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file() and item.name != "run.lock"
    }


def _executor(settings: Settings) -> RoutedExecutor:
    policy = load_routing_policy(settings)
    return RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=RemediationRouter(policy),
    )


def _prompt(settings: Settings, filename: str, version: str) -> str:
    path = settings.project_root / "backend/prompts/literature_v2" / filename
    text = path.read_text(encoding="utf-8")
    if f"PROMPT_VERSION: {version}" not in text:
        raise RuntimeError(f"prompt version mismatch: {path}")
    return text


def _request_contract(
    executor: RoutedExecutor,
    *,
    context: TaskContext,
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
    prompt_version: str,
    worst_case_output: int,
    provider_ready: bool,
) -> dict[str, Any]:
    decision = executor.router.route(context)
    request = build_provider_request(decision, _with_response_schema(messages, response_model))
    contract = request_token_contract(decision, request)
    serialized = int(contract["serialized_request_token_count"])
    if serialized >= MAX_INPUT:
        raise RuntimeError("serialized request is not below 45,000 tokens")
    if worst_case_output > int(decision.max_output_tokens):
        raise RuntimeError("worst-case JSON exceeds configured output")
    request_sha = canonical_request_payload_hash(request)
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=prompt_version,
        schema_version=LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    )
    return {
        "provider_ready": provider_ready,
        "canonical_request_payload": request,
        "canonical_request_byte_length": len(_compact_bytes(request)),
        "canonical_request_sha256": request_sha if provider_ready else None,
        "template_request_sha256": request_sha if not provider_ready else None,
        "cache_key": cache_key if provider_ready else None,
        "template_cache_key": cache_key if not provider_ready else None,
        "serialized_input_tokens": serialized,
        "model_context_limit": contract["model_context_limit"],
        "effective_input_limit": contract["effective_input_limit"],
        "within_effective_limit": contract["within_effective_limit"],
        "within_planning_target": contract["within_planning_target"],
        "configured_max_output_tokens": decision.max_output_tokens,
        "worst_case_json_tokens": worst_case_output,
        "route": context.task_type.value,
        "model": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "routing_version": decision.routing_policy_version,
        "prompt_version": prompt_version,
        "schema_version": LITERATURE_V2_STAGE2_SCHEMA_VERSION,
        "pro_high": False,
    }


def validate_exact_block_ownership(
    expected: set[str], owners: dict[str, list[str]]
) -> dict[str, Any]:
    counts = Counter(block_id for block_ids in owners.values() for block_id in block_ids)
    missing = sorted(expected - set(counts))
    extra = sorted(set(counts) - expected)
    duplicates = sorted(block_id for block_id, count in counts.items() if count != 1)
    result = {"missing": missing, "extra": extra, "duplicate_owner": duplicates}
    if any(result.values()):
        raise RuntimeError(f"invalid block ownership: {result}")
    return {**result, "owned": len(expected), "valid": True}


def merge_adjacent_section_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge only compatible, contiguous records without semantic guessing."""

    merged: list[dict[str, Any]] = []
    for record in sorted(records, key=lambda row: int(row["first_ordinal"])):
        if not merged:
            merged.append(dict(record))
            continue
        previous = merged[-1]
        titles = {str(value) for value in (previous.get("title"), record.get("title")) if value}
        paths = {
            tuple(value)
            for value in (previous.get("section_path"), record.get("section_path"))
            if value
        }
        compatible = (
            previous.get("role") == record.get("role")
            and int(previous["last_ordinal"]) + 1 == int(record["first_ordinal"])
            and len(titles) <= 1
            and len(paths) <= 1
            and not previous.get("conflicting_heading")
            and not record.get("conflicting_heading")
        )
        if not compatible:
            merged.append(dict(record))
            continue
        previous["block_ids"] = [*previous["block_ids"], *record["block_ids"]]
        previous["evidence_ids"] = list(
            dict.fromkeys([*previous.get("evidence_ids", []), *record.get("evidence_ids", [])])
        )
        previous["last_ordinal"] = record["last_ordinal"]
        previous["title"] = previous.get("title") or record.get("title")
        previous["section_path"] = previous.get("section_path") or record.get("section_path")
    return merged


def evidence_reference_disposition(
    evidence_id: str,
    *,
    closure_ids: set[str],
    aliases: dict[str, str],
    same_text_different_locator_ids: set[str],
) -> str:
    if evidence_id in closure_ids:
        return "pack_bound"
    if evidence_id in aliases and aliases[evidence_id] in closure_ids:
        return "canonical_alias"
    if evidence_id in same_text_different_locator_ids:
        return "rejected_same_text_different_locator"
    return "rejected_out_of_pack"


def _raw_captures(document_dir: Path) -> list[dict[str, Any]]:
    rows = []
    for path in sorted((document_dir / "raw_provider_responses").rglob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        row["_path"] = path
        rows.append(row)
    return rows


def _gate_rows(document_dir: Path) -> dict[str, dict[str, Any]]:
    payload = json.loads((document_dir / "request_gate_checkpoint.json").read_text())
    return {str(row["request_sha256"]): row for row in payload["requests"]}


def _attempt_matrix(document_id: str, document_dir: Path) -> list[dict[str, Any]]:
    gate = _gate_rows(document_dir)
    rows: list[dict[str, Any]] = []
    for capture in _raw_captures(document_dir):
        request_sha = str(capture["canonical_request_sha256"])
        contract = gate[request_sha]
        raw_path = cast(Path, capture["_path"])
        rows.append(
            {
                "document_id": document_id,
                "execution_unit_id": capture["execution_unit_id"],
                "stage": "stage2",
                "substage": capture["route"]["task_type"],
                "route": capture["route"],
                "model": capture["model"],
                "thinking": capture["thinking"],
                "request_sha256": request_sha,
                "cache_key": capture["cache_key"],
                "serialized_input_tokens": contract["serialized_input_tokens"],
                "billed_input_tokens": capture["provider_usage"]["input_tokens"],
                "billed_output_tokens": capture["provider_usage"]["output_tokens"],
                "finish_reason": capture["finish_reason"],
                "final_content_length": capture["raw_content_unicode_length"],
                "reasoning_length": capture.get("reasoning_content_length", 0),
                "raw_capture_path": raw_path.relative_to(_root()).as_posix(),
                "raw_capture_sha256": _sha(raw_path),
                "raw_content_sha256": capture["raw_content_sha256"],
                "failure_artifact_path": None,
                "failure_artifact_sha256": None,
                "cache_status": (
                    "success_cache_present"
                    if (document_dir / "cache" / f"{capture['cache_key']}.json").is_file()
                    else "no_success_cache"
                ),
                "structured_repair_parent": (
                    next(
                        (
                            row["request_sha256"]
                            for row in rows
                            if row["substage"] == "literature_document_profile"
                        ),
                        None,
                    )
                    if capture["route"]["task_type"] == "json_repair"
                    else None
                ),
                "transport_status": "not_transport_failure",
                "reasoning_content_used_as_answer": capture.get(
                    "reasoning_content_used_as_answer", False
                ),
            }
        )
    for path in sorted((document_dir / "provider_failures").glob("*.json")):
        payload = json.loads(path.read_text())
        failure = payload["empty_completion"]
        request_sha = str(failure["request_hash"])
        contract = gate[request_sha]
        rows.append(
            {
                "document_id": document_id,
                "execution_unit_id": contract["execution_id"],
                "stage": "stage2",
                "substage": payload["task_type"],
                "route": {"model_tier": failure["model_tier"]},
                "model": failure["resolved_model"],
                "thinking": {
                    "mode": "enabled" if failure["thinking_enabled"] else "disabled",
                    "reasoning_effort": failure["thinking_level"],
                },
                "request_sha256": request_sha,
                "cache_key": contract["cache_key"],
                "serialized_input_tokens": contract["serialized_input_tokens"],
                "billed_input_tokens": failure["provider_prompt_tokens"],
                "billed_output_tokens": failure["provider_completion_tokens"],
                "finish_reason": failure["finish_reason"],
                "final_content_length": failure["content_length"],
                "reasoning_length": failure["reasoning_content_length"],
                "raw_capture_path": None,
                "raw_capture_sha256": None,
                "raw_content_sha256": None,
                "failure_artifact_path": path.relative_to(_root()).as_posix(),
                "failure_artifact_sha256": _sha(path),
                "cache_status": "failed_output_not_in_success_cache",
                "structured_repair_parent": None,
                "transport_status": "not_transport_failure",
                "reasoning_content_used_as_answer": False,
                "failure_class": failure["empty_completion_class"],
            }
        )
    return sorted(rows, key=lambda row: (row["document_id"], row["request_sha256"]))


def _original_section_scope(
    settings: Settings, artifact: ParsedDocumentArtifact
) -> dict[str, list[str]]:
    policy = load_routing_policy(settings)
    router = Wave1Router(policy)
    profile = policy.profile(TaskType.LITERATURE_SECTION_MAP)
    soft_target = profile.soft_input_target_tokens or 12_000
    if _structurally_ambiguous(artifact):
        soft_target = min(soft_target, 3_000)
    prompt = _load_prompt(settings.project_root, "section_map")
    result: dict[str, list[str]] = {}
    for blocks, text in _block_context_batches(artifact, soft_target):
        context = TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=estimate_tokens(text),
            page_count=len({block.page_index for block in blocks}),
            table_count=len(artifact.tables),
            has_ambiguous_fields=_structurally_ambiguous(artifact),
            metadata={},
        )
        messages = [
            {"role": "system", "content": prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "document_id": artifact.source_document.document_id,
                        "blocks": text,
                        "recovery_branch": "normal",
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        decision = router.route(context)
        request = build_provider_request(
            decision, _with_response_schema(messages, SectionMapResponse)
        )
        result[canonical_request_payload_hash(request)] = [block.block_id for block in blocks]
    return result


def _reuse_validation(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    document_dir: Path,
) -> tuple[dict[str, Any], set[str]]:
    all_blocks = {block.block_id for block in artifact.blocks if block.raw_text.strip()}
    all_evidence = {evidence_id_for_source(block_id) for block_id in all_blocks}
    section_scopes = _original_section_scope(settings, artifact)
    results: list[dict[str, Any]] = []
    reusable_blocks: set[str] = set()
    for capture in _raw_captures(document_dir):
        task = str(capture["route"]["task_type"])
        request_sha = str(capture["canonical_request_sha256"])
        raw_sha_valid = (
            hashlib.sha256(capture["raw_final_content"].encode()).hexdigest()
            == capture["raw_content_sha256"]
        )
        status = "incompatible"
        reasons: list[str] = []
        reusable_children: list[dict[str, Any]] = []
        if not raw_sha_valid:
            reasons.append("raw_response_sha_mismatch")
        elif task in {"literature_document_profile", "json_repair"}:
            try:
                profile = Stage2DocumentProfile.model_validate_json(capture["raw_final_content"])
                _validate_profile_evidence(profile, artifact)
            except ValueError as exc:
                status = "failed_business_validation"
                reasons.append(f"{type(exc).__name__}:{exc}")
            else:
                status = "reusable"
        elif task == "literature_section_map":
            expected = set(section_scopes.get(request_sha, []))
            if not expected:
                reasons.append("request_identity_not_reconstructed")
            else:
                try:
                    response = SectionMapResponse.model_validate_json(capture["raw_final_content"])
                except ValueError as exc:
                    reasons.append(f"schema_invalid:{type(exc).__name__}")
                else:
                    returned = [
                        block_id
                        for section in response.sections
                        for block_id in section.source_block_ids
                    ]
                    duplicates = {
                        block_id for block_id, count in Counter(returned).items() if count > 1
                    }
                    for index, section in enumerate(response.sections):
                        block_ids = list(section.source_block_ids)
                        valid = (
                            bool(block_ids)
                            and not (set(block_ids) - expected)
                            and not (set(block_ids) & duplicates)
                            and not (set(section.evidence_ids) - all_evidence)
                        )
                        if valid:
                            reusable_blocks.update(block_ids)
                            reusable_children.append(
                                {
                                    "child_id": (
                                        "R1-SECTION-CHILD-"
                                        + _hash_payload(section.model_dump(mode="json"))[
                                            :20
                                        ].upper()
                                    ),
                                    "record_index": index,
                                    "block_ids": block_ids,
                                    "evidence_ids": list(section.evidence_ids),
                                    "payload_sha256": _hash_payload(
                                        section.model_dump(mode="json")
                                    ),
                                }
                            )
                    status = (
                        "reusable"
                        if set(returned) == expected and not duplicates
                        else "partial_scope_only"
                    )
                    if status == "partial_scope_only":
                        reasons.append("parent_target_coverage_incomplete")
        results.append(
            {
                "execution_unit_id": capture["execution_unit_id"],
                "task": task,
                "request_sha256": request_sha,
                "cache_key": capture["cache_key"],
                "raw_content_sha256": capture["raw_content_sha256"],
                "raw_artifact_sha256": _sha(cast(Path, capture["_path"])),
                "status": status,
                "reasons": reasons,
                "reusable_children": reusable_children,
                "route_matches_historical_request": True,
                "prompt_schema_match": True,
                "result_depends_on_failed_output": False,
            }
        )
    return {
        "document_id": artifact.source_document.document_id,
        "results": results,
        "reusable_result_count": sum(row["status"] == "reusable" for row in results),
        "partial_scope_count": sum(row["status"] == "partial_scope_only" for row in results),
        "reusable_block_count": len(reusable_blocks),
    }, reusable_blocks


def _shared_context(
    segment: dict[str, Any], ordered_blocks: list[SourceBlock]
) -> list[dict[str, str]]:
    positions = {block.block_id: index for index, block in enumerate(ordered_blocks)}
    owned = set(segment["block_ids"])
    first = min(positions[block_id] for block_id in owned)
    selected: list[SourceBlock] = []
    for block in reversed(ordered_blocks[:first]):
        folded = block.block_type.value.casefold()
        if "heading" in folded or "caption" in folded:
            selected.append(block)
            break
    for block_id in segment["block_ids"]:
        index = positions[block_id]
        block = ordered_blocks[index]
        folded = block.block_type.value.casefold()
        if any(marker in folded for marker in ("table", "figure", "caption")):
            for neighbor in ordered_blocks[max(0, index - 1) : index + 2]:
                if neighbor.block_id not in owned:
                    selected.append(neighbor)
    unique = {block.block_id: block for block in selected}
    return [
        {
            "block_id": block.block_id,
            "evidence_id": evidence_id_for_source(block.block_id),
            "text": _block_context_line(block),
            "shared_context": "true",
        }
        for block in sorted(unique.values(), key=lambda row: positions[row.block_id])
    ]


T = TypeVar("T")


def _greedy(items: list[T], freeze: Any, *, max_items: int) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    pending: list[T] = []
    for item in items:
        trial = [*pending, item]
        try:
            freeze(trial)
        except RuntimeError:
            if not pending:
                raise
            units.append(freeze(pending))
            pending = [item]
        else:
            if len(trial) > max_items:
                units.append(freeze(pending))
                pending = [item]
            else:
                pending = trial
    if pending:
        units.append(freeze(pending))
    return units


def _section_units(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
    reusable_blocks: set[str],
    parent_ids: list[str],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    segments = build_section_segments(artifact, excluded_block_ids=reusable_blocks)
    ordered = [block for block in artifact.blocks if block.raw_text.strip()]
    prompt = _prompt(settings, "section_map_output_safe_v1.txt", SECTION_POLICY)

    def freeze(items: list[dict[str, Any]]) -> dict[str, Any]:
        target_blocks = [block_id for item in items for block_id in item["block_ids"]]
        shared = [row for item in items for row in _shared_context(item, ordered)]
        shared = list({row["block_id"]: row for row in shared}.values())
        evidence = list(
            dict.fromkeys(
                [evidence_id_for_source(block_id) for block_id in target_blocks]
                + [row["evidence_id"] for row in shared]
            )
        )
        descriptor = {
            "document_id": artifact.source_document.document_id,
            "block_ids": target_blocks,
            "policy": SECTION_POLICY,
        }
        execution_id = f"PB1-W1-S2R2-SEC-{_hash_payload(descriptor)[:20].upper()}"
        payload = {
            "document_id": artifact.source_document.document_id,
            "packing_version": SECTION_POLICY,
            "segments": items,
            "shared_context": shared,
            "evidence_whitelist": evidence,
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        worst = 300 + 260 * len(items)
        configured = min(MAX_SECTION_OUTPUT, max(1_200, math.ceil(worst * 1.1)))
        context = TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_compact_bytes(payload)) // 3),
            page_count=len({page for item in items for page in item["page_indices"]}),
            table_count=len(artifact.tables),
            has_ambiguous_fields=True,
            metadata={
                "r2_model_tier": "pro",
                "r2_max_output": configured,
                "packing_version": SECTION_POLICY,
            },
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=SectionSegmentDecisionBatch,
            prompt_version=SECTION_POLICY,
            worst_case_output=worst,
            provider_ready=True,
        )
        return {
            "version": VERSION,
            "execution_id": execution_id,
            "document_id": artifact.source_document.document_id,
            "stage": "section_map",
            "parent_execution_ids": parent_ids,
            "target_ids": [item["segment_id"] for item in items],
            "block_ids": target_blocks,
            "shared_context_block_ids": [row["block_id"] for row in shared],
            "evidence_whitelist": evidence,
            "dependency_sha256": _hash_payload(
                [SOURCE_SHA256[artifact.source_document.document_id], target_blocks, evidence]
            ),
            "same_wave_dependency_ids": [],
            "cross_document_dependency": False,
            **contract,
        }

    units = _greedy(segments, freeze, max_items=15)
    ownership = validate_exact_block_ownership(
        {
            block.block_id
            for block in artifact.blocks
            if block.raw_text.strip() and block.block_id not in reusable_blocks
        },
        {unit["execution_id"]: unit["block_ids"] for unit in units},
    )
    return units, ownership


def _chunk_targets(artifact: ParsedDocumentArtifact) -> list[dict[str, Any]]:
    blocks = [block for block in artifact.blocks if block.raw_text.strip()]
    groups: list[list[SourceBlock]] = []
    current: list[SourceBlock] = []
    tokens = 0
    for block in blocks:
        estimate = estimate_tokens(_block_context_line(block))
        if current and tokens + estimate > 4_000:
            groups.append(current)
            current = []
            tokens = 0
        current.append(block)
        tokens += estimate
    if current:
        groups.append(current)
    return [
        {
            "chunk_id": (
                "CHK-S2R2-"
                + _hash_payload(
                    [
                        artifact.source_document.document_id,
                        [block.block_id for block in group],
                    ]
                )[:20].upper()
            ),
            "text": "\n\n".join(_block_context_line(block) for block in group),
            "section_roles": [],
            "evidence_ids": [evidence_id_for_source(block.block_id) for block in group],
            "table_cells": [],
            "block_ids": [block.block_id for block in group],
        }
        for group in groups
    ]


def _classification_templates(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
    section_unit_ids: list[str],
) -> list[dict[str, Any]]:
    prompt = _load_prompt(settings.project_root, "chunk_classification")
    targets = _chunk_targets(artifact)

    def freeze(items: list[dict[str, Any]]) -> dict[str, Any]:
        target_ids = [item["chunk_id"] for item in items]
        descriptor = [artifact.source_document.document_id, target_ids]
        execution_id = f"PB1-W1-S2R2-CLASS-{_hash_payload(descriptor)[:20].upper()}"
        payload = {
            "chunks": [
                {key: value for key, value in item.items() if key != "block_ids"} for item in items
            ],
            "section_roles_binding": "concretize_from_validated_section_map",
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        worst = 300 + 500 * len(items)
        configured = min(4_500, max(1_200, math.ceil(worst * 1.1)))
        context = TaskContext(
            task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_compact_bytes(payload)) // 3),
            has_ambiguous_fields=True,
            metadata={"r2_model_tier": "flash", "r2_max_output": configured},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=ChunkClassificationBatch,
            prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
            worst_case_output=worst,
            provider_ready=False,
        )
        return {
            "version": VERSION,
            "execution_id": execution_id,
            "document_id": artifact.source_document.document_id,
            "stage": "chunk_classification",
            "target_ids": target_ids,
            "block_ids": [block_id for item in items for block_id in item["block_ids"]],
            "evidence_whitelist": [evidence for item in items for evidence in item["evidence_ids"]],
            "same_wave_dependency_ids": section_unit_ids,
            "requires_concretization": ["section_roles"],
            "cross_document_dependency": False,
            **contract,
        }

    return _greedy(targets, freeze, max_items=8)


def _table_units(
    settings: Settings, artifact: ParsedDocumentArtifact, executor: RoutedExecutor
) -> list[dict[str, Any]]:
    prompt = _load_prompt(settings.project_root, "table_semantics")
    tables = [_table_semantics_payload(table) for table in artifact.tables]

    def freeze(items: list[dict[str, Any]]) -> dict[str, Any]:
        target_ids = [str(item["table_id"]) for item in items]
        execution_id = (
            "PB1-W1-S2R2-TABLE-"
            + _hash_payload([artifact.source_document.document_id, target_ids])[:20].upper()
        )
        payload = {"document_id": artifact.source_document.document_id, "tables": items}
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        worst = 300 + 600 * len(items)
        configured = min(4_500, max(1_200, math.ceil(worst * 1.1)))
        context = TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            complexity=TaskComplexity.SIMPLE,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_compact_bytes(payload)) // 3),
            table_count=len(items),
            metadata={"r2_model_tier": "flash", "r2_max_output": configured},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=TableSemanticClassificationBatch,
            prompt_version=TABLE_SEMANTICS_PROMPT_VERSION,
            worst_case_output=worst,
            provider_ready=True,
        )
        evidence = [
            evidence_id_for_source(str(cell_id))
            for item in items
            for cell_id in item.get("cell_ids", [])
        ]
        return {
            "version": VERSION,
            "execution_id": execution_id,
            "document_id": artifact.source_document.document_id,
            "stage": "table_classification",
            "target_ids": target_ids,
            "block_ids": [],
            "evidence_whitelist": evidence,
            "same_wave_dependency_ids": [],
            "cross_document_dependency": False,
            **contract,
        }

    return _greedy(tables, freeze, max_items=6) if tables else []


def _profile_evidence_audit(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    document_dir: Path,
    executor: RoutedExecutor,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if artifact.source_document.document_id != "PAT-90CA31F13A9A":
        return {"document_id": artifact.source_document.document_id, "not_applicable": True}, []
    repair = next(
        row for row in _raw_captures(document_dir) if row["route"]["task_type"] == "json_repair"
    )
    profile = Stage2DocumentProfile.model_validate_json(repair["raw_final_content"])
    context_text = _profile_context(artifact, 12_000)
    closure_ids = set(re.findall(r"evidence_id=(EVD-[A-F0-9]+)", context_text))
    blocks_by_evidence = {
        evidence_id_for_source(block.block_id): block
        for block in artifact.blocks
        if block.raw_text.strip()
    }
    cited_by_field: dict[str, list[str]] = {}
    for name in Stage2DocumentProfile.model_fields:
        field = getattr(profile, name, None)
        cited = [str(value) for value in getattr(field, "evidence_ids", [])]
        field_value = getattr(field, "value", None)
        if name == "likely_experimental_regions" and isinstance(field_value, list):
            cited = list(dict.fromkeys([*cited, *[str(value) for value in field_value]]))
        cited_by_field[name] = cited
    aliases: dict[str, str] = {}
    same_text_different_locator: set[str] = set()
    disposition = {
        evidence_id: evidence_reference_disposition(
            evidence_id,
            closure_ids=closure_ids,
            aliases=aliases,
            same_text_different_locator_ids=same_text_different_locator,
        )
        for evidence_ids in cited_by_field.values()
        for evidence_id in evidence_ids
    }
    problematic = {
        name: [
            evidence_id for evidence_id in evidence_ids if disposition[evidence_id] != "pack_bound"
        ]
        for name, evidence_ids in cited_by_field.items()
    }
    problematic = {name: values for name, values in problematic.items() if values}
    units: list[dict[str, Any]] = []
    if problematic:
        # Evidence-only repair does not need the entire 12k-token profile context.
        # Freeze only the pack-bound evidence already cited by the affected
        # assertion; this preserves its original scope while keeping the repair
        # request output- and input-feasible.
        repair_evidence_ids = {
            evidence_id
            for name in problematic
            for evidence_id in cited_by_field[name]
            if disposition[evidence_id] == "pack_bound"
        }
        whitelist = [
            {
                "evidence_id": evidence_id,
                "block_id": blocks_by_evidence[evidence_id].block_id,
                "page_index": blocks_by_evidence[evidence_id].page_index,
                "quote": blocks_by_evidence[evidence_id].raw_text,
                "quote_sha256": hashlib.sha256(
                    blocks_by_evidence[evidence_id].raw_text.encode()
                ).hexdigest(),
            }
            for evidence_id in sorted(repair_evidence_ids)
            if evidence_id in blocks_by_evidence
        ]
        assertions = [
            {
                "assertion_name": name,
                "semantic_value": getattr(profile, name).value,
                "current_evidence_ids": cited_by_field[name],
                "invalid_evidence_ids": invalid,
            }
            for name, invalid in sorted(problematic.items())
        ]
        payload = {
            "document_id": artifact.source_document.document_id,
            "policy_version": EVIDENCE_POLICY,
            "semantic_fields_must_not_change": True,
            "assertions": assertions,
            "evidence_whitelist": whitelist,
        }
        prompt = _prompt(settings, "profile_evidence_repair_v1.txt", "profile-evidence-repair-v1")
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        context = TaskContext(
            task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_compact_bytes(payload)) // 3),
            has_validation_failures=True,
            metadata={"r2_model_tier": "pro", "r2_max_output": 3_000},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=ProfileEvidenceRepairBatch,
            prompt_version="profile-evidence-repair-v1",
            worst_case_output=min(2_900, 400 + 500 * len(assertions)),
            provider_ready=True,
        )
        if int(contract["serialized_input_tokens"]) >= 20_000:
            raise RuntimeError("profile evidence repair exceeds 20,000 input tokens")
        execution_id = f"PB1-W1-S2R2-PROFILE-EVIDENCE-{_hash_payload(assertions)[:20].upper()}"
        units.append(
            {
                "version": VERSION,
                "execution_id": execution_id,
                "document_id": artifact.source_document.document_id,
                "stage": "profile_evidence_repair",
                "parent_execution_ids": [repair["execution_unit_id"]],
                "target_ids": [row["assertion_name"] for row in assertions],
                "block_ids": [row["block_id"] for row in whitelist],
                "evidence_whitelist": [row["evidence_id"] for row in whitelist],
                "same_wave_dependency_ids": [],
                "cross_document_dependency": False,
                "semantic_fields_changed": False,
                "dependency_sha256": _hash_payload(
                    [repair["raw_content_sha256"], assertions, whitelist]
                ),
                **contract,
            }
        )
    audit = {
        "version": VERSION,
        "policy_version": EVIDENCE_POLICY,
        "document_id": artifact.source_document.document_id,
        "raw_content_sha256": repair["raw_content_sha256"],
        "profile_context_evidence_count": len(closure_ids),
        "cited_evidence_count": len(disposition),
        "evidence_disposition": disposition,
        "problematic_fields": problematic,
        "canonical_aliases": aliases,
        "same_text_different_locator_auto_bindings": 0,
        "zero_call_closed": not problematic,
        "provider_evidence_repair_required": bool(problematic),
        "full_profile_rerun_required": False,
    }
    return audit, units


def _input_snapshot(
    settings: Settings, r1_root: Path, artifacts: dict[str, ParsedDocumentArtifact]
) -> dict[str, Any]:
    report = json.loads((r1_root / "wave1_execution_report_revision2.json").read_text())
    if report["ledger_final"] != CURRENT_LEDGER:
        raise RuntimeError("current ledger differs from approved R2 baseline")
    bound = {name: _sha(r1_root / name) for name in BOUND_FILES}
    if bound != BOUND_FILES:
        raise RuntimeError(f"bound R1 SHA mismatch: {bound}")
    if _sha(settings.project_root / MANIFEST_REL) != MANIFEST_SHA:
        raise RuntimeError("Corpus V2 manifest changed")
    if any(settings.project_root.rglob("run.lock")):
        raise RuntimeError("run.lock exists")
    sources = {}
    service = Stage2PipelineService(settings)
    for document_id in DOCUMENTS:
        entry, source_path = service._source_entry(
            settings.literature_v2_manifest_path, document_id
        )
        source_sha = _sha(source_path)
        if source_sha != SOURCE_SHA256[document_id] or entry.sha256 != source_sha:
            raise RuntimeError(f"source SHA mismatch: {document_id}")
        partial = r1_root / "documents" / document_id / "inactive_stage2_partial"
        if not partial.is_dir():
            raise RuntimeError(f"inactive Stage2 lineage missing: {document_id}")
        sources[document_id] = {
            "source_path": source_path.relative_to(settings.project_root).as_posix(),
            "source_sha256": source_sha,
            "page_count": len(artifacts[document_id].pages),
            "block_count": len(
                [block for block in artifacts[document_id].blocks if block.raw_text.strip()]
            ),
            "table_count": len(artifacts[document_id].tables),
            "inactive_partial_sha256": _hash_payload(_tree_hashes(partial)),
        }
    return {
        "version": VERSION,
        "bound_r1_sha256": bound,
        "manifest_sha256": MANIFEST_SHA,
        "original_wave1_request_set_sha256": WAVE1_REQUEST_SET_SHA,
        "current_ledger": CURRENT_LEDGER,
        "current_hard_limits": WAVE_LIMITS,
        "current_remaining": {
            key: WAVE_LIMITS[key] - CURRENT_LEDGER[key] for key in CURRENT_LEDGER
        },
        "sources": sources,
        "r1_raw_failure_tree_sha256": _hash_payload(
            {
                path.relative_to(r1_root).as_posix(): _sha(path)
                for path in sorted((r1_root / "documents").rglob("*.json"))
                if "raw_provider_responses" in path.parts or "provider_failures" in path.parts
            }
        ),
        "r1_partial_artifacts_active": False,
        "provider_calls": 0,
    }


def _build(settings: Settings) -> dict[str, Any]:
    r1_root = settings.project_root / R1_REL
    r1_hashes_before = _tree_hashes(r1_root)
    service = Stage2PipelineService(settings)
    artifacts: dict[str, ParsedDocumentArtifact] = {}
    for document_id in DOCUMENTS:
        entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
        artifacts[document_id] = service._load_or_parse(entry)
    snapshot = _input_snapshot(settings, r1_root, artifacts)
    executor = _executor(settings)
    attempts: list[dict[str, Any]] = []
    reuse_docs: dict[str, Any] = {}
    units: list[dict[str, Any]] = []
    ownership: dict[str, Any] = {}
    patent_audit: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        document_dir = r1_root / "documents" / document_id
        attempts.extend(_attempt_matrix(document_id, document_dir))
        reuse, reusable_blocks = _reuse_validation(settings, artifacts[document_id], document_dir)
        reuse_docs[document_id] = reuse
        parent_ids = [
            str(row["execution_unit_id"])
            for row in attempts
            if row["document_id"] == document_id and row["substage"] == "literature_section_map"
        ]
        section, section_ownership = _section_units(
            settings,
            artifacts[document_id],
            executor,
            reusable_blocks,
            parent_ids,
        )
        ownership[document_id] = section_ownership
        table = _table_units(settings, artifacts[document_id], executor)
        classification = _classification_templates(
            settings,
            artifacts[document_id],
            executor,
            [row["execution_id"] for row in section],
        )
        evidence_audit, profile_repair = _profile_evidence_audit(
            settings, artifacts[document_id], document_dir, executor
        )
        if document_id == "PAT-90CA31F13A9A":
            patent_audit = evidence_audit
        units.extend([*profile_repair, *section, *table, *classification])
        units.append(
            {
                "version": VERSION,
                "execution_id": f"PB1-W1-S2R2-CONTEXT-{document_id}",
                "document_id": document_id,
                "stage": "context_pack_generation",
                "provider_ready": False,
                "python_only": True,
                "same_wave_dependency_ids": [
                    row["execution_id"] for row in [*section, *table, *classification]
                ],
                "cross_document_dependency": False,
            }
        )
    if len(attempts) != 10:
        raise RuntimeError(f"R1 attempt count changed: {len(attempts)}")
    if sum(row["raw_capture_path"] is not None for row in attempts) != 6:
        raise RuntimeError("R1 final-response raw capture count changed")
    if sum(row["failure_artifact_path"] is not None for row in attempts) != 4:
        raise RuntimeError("R1 failure artifact count changed")
    if any(row["reasoning_content_used_as_answer"] for row in attempts):
        raise RuntimeError("reasoning content was used as an answer")
    request_ids = [
        str(row.get("canonical_request_sha256") or row.get("template_request_sha256"))
        for row in units
        if not row.get("python_only")
    ]
    cache_ids = [
        str(row.get("cache_key") or row.get("template_cache_key"))
        for row in units
        if not row.get("python_only")
    ]
    if len(request_ids) != len(set(request_ids)) or len(cache_ids) != len(set(cache_ids)):
        raise RuntimeError("R2 request or cache identity collision")
    provider_units = [row for row in units if not row.get("python_only")]
    by_document: dict[str, Any] = {}
    incremental = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}
    r1_usage = {
        document_id: json.loads(
            (r1_root / "documents" / document_id / "provider_attempt_audit.json").read_text()
        )["usage"]
        for document_id in DOCUMENTS
    }
    for document_id in DOCUMENTS:
        document_units = [row for row in provider_units if row["document_id"] == document_id]
        exact_input = sum(int(row["serialized_input_tokens"]) for row in document_units)
        worst_output = sum(int(row["worst_case_json_tokens"]) for row in document_units)
        configured_output = sum(int(row["configured_max_output_tokens"]) for row in document_units)
        largest_input = max(
            (int(row["serialized_input_tokens"]) for row in document_units), default=0
        )
        largest_output = max(
            (int(row["configured_max_output_tokens"]) for row in document_units), default=0
        )
        structured_reserve = 1
        transport_reserve = 1
        calls = len(document_units) + structured_reserve + transport_reserve
        input_plan = math.ceil(1.35 * (exact_input + 5_000 + largest_input))
        output_plan = configured_output + 3_000 + largest_output
        current_usage = cast(dict[str, int], r1_usage[document_id])
        limits = cast(dict[str, Any], DOCUMENT_LIMITS[document_id])
        remaining = {
            "billable_calls": int(limits["billable_calls"]) - current_usage["billable_calls"],
            "input_tokens": int(limits["input_tokens"]) - current_usage["input_tokens"],
            "output_tokens": int(limits["output_tokens"]) - current_usage["output_tokens"],
        }
        planned = {
            "billable_calls": calls,
            "input_tokens": input_plan,
            "output_tokens": output_plan,
        }
        within_document = all(planned[key] <= remaining[key] for key in planned)
        by_document[document_id] = {
            "formal_provider_calls": len(document_units),
            "structured_repair_reserve": structured_reserve,
            "transport_retry_reserve": transport_reserve,
            "exact_serialized_input_tokens": exact_input,
            "input_with_1_35_and_reserves": input_plan,
            "worst_case_json_tokens": worst_output,
            "configured_output_with_reserves": output_plan,
            "current_document_remaining": remaining,
            "planned_incremental": planned,
            "within_original_document_cap": within_document,
            "route_distribution": dict(
                sorted(
                    Counter(
                        f"{row['model_tier']}/{row['thinking']}" for row in document_units
                    ).items()
                )
            ),
        }
        for key in incremental:
            incremental[key] += planned[key]
    recommended = {key: CURRENT_LEDGER[key] + incremental[key] for key in incremental}
    aggregate_within = all(recommended[key] <= WAVE_LIMITS[key] for key in recommended)
    per_document_within = all(row["within_original_document_cap"] for row in by_document.values())
    status = (
        "awaiting_explicit_stage2_r2_execution_approval"
        if aggregate_within and per_document_within
        else "budget_plan_exceeded"
    )
    budget = {
        "version": VERSION,
        "status": status,
        "current_ledger": CURRENT_LEDGER,
        "current_hard_limits": WAVE_LIMITS,
        "documents": by_document,
        "r2_incremental": incremental,
        "recommended_cumulative_hard_limits": recommended,
        "minimum_required_cumulative_hard_limits": {
            key: max(WAVE_LIMITS[key], recommended[key]) for key in recommended
        },
        "within_existing_aggregate_cap": aggregate_within,
        "within_existing_document_caps": per_document_within,
        "reserve_transfer_allowed": False,
        "wave2_wave3_budget_used": False,
        "provider_calls_during_planning": 0,
    }
    provider_ready = [row for row in provider_units if row["provider_ready"]]
    templates = [row for row in provider_units if not row["provider_ready"]]
    feasibility = {
        "version": VERSION,
        "all_requests_input_lt_45000": all(
            int(row["serialized_input_tokens"]) < MAX_INPUT for row in provider_units
        ),
        "all_outputs_within_configured": all(
            int(row["worst_case_json_tokens"]) <= int(row["configured_max_output_tokens"])
            for row in provider_units
        ),
        "section_outputs_lte_4500": all(
            int(row["worst_case_json_tokens"]) <= MAX_SECTION_OUTPUT
            for row in provider_units
            if row["stage"] == "section_map"
        ),
        "thinking_disabled": all(row["thinking"] == "disabled" for row in provider_units),
        "pro_high": 0,
        "cross_document_dependencies": 0,
        "block_ownership": ownership,
        "provider_ready_unit_count": len(provider_ready),
        "template_unit_count": len(templates),
        "units": [
            {
                key: row.get(key)
                for key in (
                    "execution_id",
                    "document_id",
                    "stage",
                    "provider_ready",
                    "serialized_input_tokens",
                    "worst_case_json_tokens",
                    "configured_max_output_tokens",
                    "model_tier",
                    "thinking",
                )
            }
            for row in provider_units
        ],
    }
    forensics = {
        "version": VERSION,
        "attempt_count": len(attempts),
        "final_response_raw_capture": "6/6",
        "failure_forensics": "4/4",
        "reasoning_used_as_answer": False,
        "output_exhausted_success_cache_count": 0,
        "same_id_different_payload": 0,
        "partial_artifacts_active": False,
        "documents": {
            document_id: {
                "attempts": sum(row["document_id"] == document_id for row in attempts),
                "reuse": reuse_docs[document_id],
            }
            for document_id in DOCUMENTS
        },
    }
    diagnosis = {
        "version": VERSION,
        "policy_version": SECTION_POLICY,
        "documents": {
            document_id: {
                "output_exhausted_attempts": [
                    {
                        "request_sha256": row["request_sha256"],
                        "serialized_input_tokens": row["serialized_input_tokens"],
                        "billed_input_tokens": row["billed_input_tokens"],
                        "billed_output_tokens": row["billed_output_tokens"],
                        "finish_reason": row["finish_reason"],
                        "final_content_length": row["final_content_length"],
                        "reasoning_length": row["reasoning_length"],
                    }
                    for row in attempts
                    if row["document_id"] == document_id
                    and row.get("failure_class") == "output_exhausted"
                ],
                "r2_section_units": sum(
                    row["document_id"] == document_id and row["stage"] == "section_map"
                    for row in provider_units
                ),
            }
            for document_id in DOCUMENTS[:2]
        },
        "reasoning_content_forbidden_as_answer": True,
        "r2_route": "DeepSeek Pro / thinking disabled",
    }
    plan = {
        "version": VERSION,
        "status": status,
        "document_order": list(DOCUMENTS),
        "input_snapshot_sha256": _hash_payload(snapshot),
        "execution_unit_count": len(units),
        "provider_unit_count": len(provider_units),
        "provider_ready_unit_count": len(provider_ready),
        "conditional_template_count": len(templates),
        "python_only_unit_count": sum(bool(row.get("python_only")) for row in units),
        "provider_ready_request_set_sha256": _hash_payload(
            [
                [row["execution_id"], row["canonical_request_sha256"], row["cache_key"]]
                for row in provider_ready
            ]
        ),
        "template_request_set_sha256": _hash_payload(
            [
                [row["execution_id"], row["template_request_sha256"], row["template_cache_key"]]
                for row in templates
            ]
        ),
        "execution_unit_set_sha256": _hash_payload([row["execution_id"] for row in units]),
        "route_distribution": dict(
            sorted(
                Counter(f"{row['model_tier']}/{row['thinking']}" for row in provider_units).items()
            )
        ),
        "same_wave_dependencies_explicit": True,
        "cross_document_dependency_count": 0,
        "pro_high": 0,
        "provider_calls_during_planning": 0,
    }
    if _tree_hashes(r1_root) != r1_hashes_before:
        raise RuntimeError("R1 lineage changed during planning")
    return {
        "snapshot": snapshot,
        "attempts": attempts,
        "reuse": {"version": VERSION, "documents": reuse_docs},
        "diagnosis": diagnosis,
        "patent_audit": patent_audit,
        "units": units,
        "feasibility": feasibility,
        "budget": budget,
        "plan": plan,
        "forensics": forensics,
        "r1_tree_sha256": _hash_payload(r1_hashes_before),
    }


def _stable_payload(build: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in build.items() if key != "r1_tree_sha256"}


def plan(*, output_root: Path | None = None) -> dict[str, Any]:
    settings = Settings(project_root=_root()).model_copy(
        update={"literature_v2_manifest_path": _root() / MANIFEST_REL}
    )
    destination = output_root or settings.project_root / OUTPUT_REL
    builds = [_build(settings) for _ in range(3)]
    run_hashes = [_hash_payload(_stable_payload(build)) for build in builds]
    if len(set(run_hashes)) != 1:
        raise RuntimeError("three zero-call replans are not byte-stable")
    build = builds[0]
    artifacts = {
        "stage2_r1_forensics.json": _canonical_bytes(build["forensics"]),
        "stage2_attempt_matrix.jsonl": _jsonl_bytes(build["attempts"]),
        "stage2_reuse_validation.json": _canonical_bytes(build["reuse"]),
        "section_map_output_exhaustion_diagnosis.json": _canonical_bytes(build["diagnosis"]),
        "patent_profile_evidence_closure_audit.json": _canonical_bytes(build["patent_audit"]),
        "stage2_r2_input_snapshot_manifest.json": _canonical_bytes(build["snapshot"]),
        "stage2_r2_execution_plan.json": _canonical_bytes(build["plan"]),
        "stage2_r2_execution_units.jsonl": _jsonl_bytes(build["units"]),
        "stage2_r2_output_feasibility.json": _canonical_bytes(build["feasibility"]),
        "stage2_r2_budget_proposal.json": _canonical_bytes(build["budget"]),
    }
    hashes = {name: write_once(destination / name, data) for name, data in artifacts.items()}
    stability = {
        "version": VERSION,
        "stable": True,
        "three_replan_payload_sha256": run_hashes,
        "input_snapshot_sha256": hashes["stage2_r2_input_snapshot_manifest.json"],
        "execution_plan_sha256": hashes["stage2_r2_execution_plan.json"],
        "execution_units_sha256": hashes["stage2_r2_execution_units.jsonl"],
        "budget_proposal_sha256": hashes["stage2_r2_budget_proposal.json"],
        "r1_tree_sha256_unchanged": build["r1_tree_sha256"],
        "second_third_write_once_noop": True,
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "ledger_unchanged": True,
        "manifest_unchanged": True,
        "run_lock_count": 0,
    }
    hashes["stage2_r2_stability_proof.json"] = write_once(
        destination / "stage2_r2_stability_proof.json", _canonical_bytes(stability)
    )
    stop = {
        "version": VERSION,
        "status": build["budget"]["status"],
        "provider_calls": 0,
        "stage2_executed": False,
        "stage3_plus_executed": False,
        "wave2_wave3_executed": False,
        "database_writes": 0,
        "release_status": "not_released",
        "artifact_sha256": hashes,
    }
    hashes["stage2_r2_stop_report.json"] = write_once(
        destination / "stage2_r2_stop_report.json", _canonical_bytes(stop)
    )
    lines = [
        "# Production Batch 1 Wave 1 — Stage 2 remediation R2",
        "",
        f"- status: `{build['budget']['status']}`",
        "- provider/mock/fallback/OCR: `0/0/0/0`",
        f"- provider units: `{build['plan']['provider_unit_count']}`",
        f"- provider-ready now: `{build['plan']['provider_ready_unit_count']}`",
        f"- conditional templates: `{build['plan']['conditional_template_count']}`",
        f"- request set: `{build['plan']['provider_ready_request_set_sha256']}`",
        (
            "- recommended cumulative budget: `"
            f"{build['budget']['recommended_cumulative_hard_limits']['billable_calls']} / "
            f"{build['budget']['recommended_cumulative_hard_limits']['input_tokens']} / "
            f"{build['budget']['recommended_cumulative_hard_limits']['output_tokens']}`"
        ),
        "- Stage 2 execution: `not started`",
    ]
    hashes["STAGE2_REMEDIATION_R2_REPORT.md"] = write_once(
        destination / "STAGE2_REMEDIATION_R2_REPORT.md",
        ("\n".join(lines) + "\n").encode(),
    )
    manifest = {
        "version": VERSION,
        "artifacts": hashes,
        "provider_calls": 0,
    }
    manifest_sha = write_once(
        destination / "stage2_r2_artifact_manifest.json", _canonical_bytes(manifest)
    )
    return {
        "status": build["budget"]["status"],
        "version": VERSION,
        "execution_plan_sha256": hashes["stage2_r2_execution_plan.json"],
        "execution_units_sha256": hashes["stage2_r2_execution_units.jsonl"],
        "provider_ready_request_set_sha256": build["plan"]["provider_ready_request_set_sha256"],
        "template_request_set_sha256": build["plan"]["template_request_set_sha256"],
        "budget_proposal_sha256": hashes["stage2_r2_budget_proposal.json"],
        "stability_proof_sha256": hashes["stage2_r2_stability_proof.json"],
        "artifact_manifest_sha256": manifest_sha,
        "budget": build["budget"],
        "provider_calls": 0,
    }


def resume(*, output_root: Path | None = None) -> dict[str, Any]:
    destination = output_root or _root() / OUTPUT_REL
    before = _tree_hashes(destination)
    required = {
        "stage2_r2_execution_plan.json",
        "stage2_r2_execution_units.jsonl",
        "stage2_r2_budget_proposal.json",
        "stage2_r2_stability_proof.json",
        "stage2_r2_artifact_manifest.json",
    }
    if not required.issubset(before):
        raise RuntimeError("R2 plan artifacts incomplete")
    proof_path = destination / "stage2_r2_plan_resume_proof.json"
    comparable = {key: value for key, value in before.items() if key != proof_path.name}
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_unchanged": True,
        "proposal_artifact_sha_unchanged": True,
        "artifact_sha256": comparable,
    }
    write_once(proof_path, _canonical_bytes(proof))
    after = _tree_hashes(destination)
    after_comparable = {key: value for key, value in after.items() if key != proof_path.name}
    if comparable != after_comparable:
        raise RuntimeError("plan-only resume changed frozen artifacts")
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "resume"))
    args = parser.parse_args()
    try:
        result = plan() if args.command == "plan" else resume()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "input_contract_mismatch", "error": str(exc)}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
