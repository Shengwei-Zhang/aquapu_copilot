"""Zero-provider Stage 2 packing/remediation plan for the Literature V2 canary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar, cast

from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    ChunkClassificationBatch,
    DocumentType,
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
    request_token_contract,
)
from backend.llm.routing.models import (
    RiskLevel,
    RouteDecision,
    TaskComplexity,
    TaskContext,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_batch_execution import (
    AGGREGATE_CAP,
    DOCUMENTS,
    CanaryRouter,
)
from backend.services.literature.stage2_chunking import (
    estimate_tokens,
    evidence_id_for_source,
)
from backend.services.literature.stage2_pipeline import (
    CHUNK_CLASSIFICATION_PROMPT_VERSION,
    PROFILE_PROMPT_VERSION,
    SECTION_MAP_PROMPT_VERSION,
    TABLE_SEMANTICS_PROMPT_VERSION,
    Stage2PipelineService,
    _block_context_batches,
    _block_context_line,
    _load_prompt,
    _structurally_ambiguous,
    _table_semantics_payload,
    _validate_profile_evidence,
)

VERSION = "canary-stage2-remediation-r2"
PACKING_VERSION = "section-map-packing-v2"
PROFILE_COMPAT_VERSION = "document-profile-singleton-array-compat-v1"
CLASSIFICATION_PACKING_VERSION = "chunk-classification-packing-v2"
PROMPT_VERSION = "literature-section-map-packing-v2"
R1_ROOT_REL = Path("data/real_data/literature/11_scale_readiness/canary_execution_r1")
R2_ROOT_REL = Path("data/real_data/literature/11_scale_readiness/canary_stage2_remediation_r2")
PREFERRED_MIN_INPUT = 25_000
PREFERRED_MAX_INPUT = 45_000
MAX_WORST_OUTPUT = 6_000
TRANSPORT_RESERVE = 3

R1_BASELINES = {
    "LIT-BE96EA1BB581": (18, 83_440, 25_592, 18, 0),
    "PAT-7A94C83A6C17": (2, 17_704, 1_817, 2, 0),
    "LIT-E41A64C91F28": (28, 117_513, 56_493, 27, 1),
}


class SectionSegmentLabel(BaseModel):
    segment_id: str
    role: SectionRole
    title: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    reason: str = Field(max_length=512)


class SectionSegmentLabelBatch(BaseModel):
    document_id: str
    results: list[SectionSegmentLabel]


class NoProviderCallsAllowed:
    """Planning provider that makes accidental execution fail immediately."""

    last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(self, *_: Any, **__: Any) -> str:
        raise RuntimeError("provider calls are forbidden during Stage 2 R2 planning")


class Stage2R2Router(CanaryRouter):
    """Frozen Stage 2 R2 route with a 6000-token structured-output ceiling."""

    def route(self, context: TaskContext) -> RouteDecision:
        decision = super().route(context)
        maximum_output = min(6_000, decision.max_output_tokens)
        model = self.policy.model_config_for(str(decision.model_name))
        safety = max(
            self.policy.safety_margin_tokens,
            math.ceil(model.context_window * self.policy.safety_margin_fraction),
        )
        return decision.model_copy(
            update={
                "max_output_tokens": maximum_output,
                "effective_input_limit": model.context_window - maximum_output - safety,
            }
        )


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _hash_payload(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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


def _write_once(path: Path, data: bytes) -> str:
    if path.exists():
        if path.read_bytes() != data:
            raise RuntimeError(f"write-once artifact differs: {path}")
    else:
        _atomic_write(path, data)
    return _sha(path)


def _jsonl_bytes(rows: Iterable[dict[str, Any]]) -> bytes:
    return b"".join(_canonical_bytes(row) for row in rows)


def _tree_hashes(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file() and item.name != "run.lock"
    }


def validate_singleton_profile_array(
    raw_content: str,
    *,
    known_evidence_ids: set[str],
) -> tuple[Stage2DocumentProfile | None, dict[str, Any]]:
    """Apply the narrowly approved top-level singleton-array compatibility."""

    raw_sha = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()
    try:
        payload = json.loads(raw_content)
    except json.JSONDecodeError as exc:
        return None, {"eligible": False, "reason": "invalid_json", "detail": str(exc)}
    base = {
        "policy_version": PROFILE_COMPAT_VERSION,
        "raw_content_sha256": raw_sha,
        "top_level_type": type(payload).__name__,
        "semantic_fields_changed": False,
    }
    if not isinstance(payload, list):
        return None, {**base, "eligible": False, "reason": "top_level_not_array"}
    if len(payload) != 1:
        return None, {
            **base,
            "eligible": False,
            "reason": "array_length_not_one",
            "array_length": len(payload),
        }
    if not isinstance(payload[0], dict):
        return None, {**base, "eligible": False, "reason": "singleton_not_object"}
    unknown_fields = sorted(set(payload[0]) - set(Stage2DocumentProfile.model_fields))
    if unknown_fields:
        return None, {
            **base,
            "eligible": False,
            "reason": "unknown_fields",
            "unknown_fields": unknown_fields,
        }
    try:
        profile = Stage2DocumentProfile.model_validate(payload[0])
    except ValueError as exc:
        return None, {**base, "eligible": False, "reason": "schema_invalid", "detail": str(exc)}
    cited: set[str] = set()
    for name in Stage2DocumentProfile.model_fields:
        field = getattr(profile, name, None)
        evidence_ids = getattr(field, "evidence_ids", None)
        if evidence_ids is not None:
            cited.update(str(evidence_id) for evidence_id in evidence_ids)
    unknown_evidence = sorted(cited - known_evidence_ids)
    if unknown_evidence:
        return None, {
            **base,
            "eligible": False,
            "reason": "evidence_outside_request_whitelist",
            "unknown_evidence_ids": unknown_evidence,
        }
    normalized = profile.model_dump(mode="json")
    return profile, {
        **base,
        "eligible": True,
        "reason": "migrated_validated_singleton_array",
        "normalized_payload_sha256": _hash_payload(normalized),
    }


def _load_raw_captures(r1_root: Path, document_id: str) -> list[dict[str, Any]]:
    rows = []
    root = r1_root / "raw_provider_responses" / document_id
    for path in sorted(root.rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["_path"] = path
        rows.append(payload)
    return rows


def _prompt(settings: Settings, name: str) -> str:
    if name == "section_map_v2":
        path = settings.project_root / "backend/prompts/literature_v2/section_map_packing_v2.txt"
        text = path.read_text(encoding="utf-8")
        if f"PROMPT_VERSION: {PROMPT_VERSION}" not in text:
            raise RuntimeError("Stage 2 packing prompt version mismatch")
        return text
    return _load_prompt(settings.project_root, name)


def _executor(settings: Settings) -> RoutedExecutor:
    policy = load_routing_policy(settings)
    return RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=Stage2R2Router(policy),
    )


def _request_contract(
    executor: RoutedExecutor,
    *,
    context: TaskContext,
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
    prompt_version: str,
    worst_case_output_tokens: int,
) -> dict[str, Any]:
    decision = executor.router.route(context)
    request = build_provider_request(decision, _with_response_schema(messages, response_model))
    token_contract = request_token_contract(decision, request)
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=prompt_version,
        schema_version=LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    )
    if int(token_contract["serialized_request_token_count"]) > PREFERRED_MAX_INPUT:
        raise RuntimeError("R2 request exceeds 45k planning ceiling")
    if worst_case_output_tokens >= MAX_WORST_OUTPUT:
        raise RuntimeError("R2 request exceeds 6k worst-case output ceiling")
    return {
        "canonical_request_sha256": _hash_payload(request),
        "cache_key": cache_key,
        "serialized_input_tokens": token_contract["serialized_request_token_count"],
        "model_context_limit": token_contract["model_context_limit"],
        "configured_max_output_tokens": token_contract["configured_max_output_tokens"],
        "effective_input_limit": token_contract["effective_input_limit"],
        "planning_target_limit": token_contract["planning_target_limit"],
        "within_effective_limit": token_contract["within_effective_limit"],
        "within_planning_target": token_contract["within_planning_target"],
        "worst_case_output_tokens": worst_case_output_tokens,
        "model_tier": decision.model_tier.value,
        "model": decision.model_name,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "route": context.task_type.value,
        "prompt_version": prompt_version,
        "schema_version": LITERATURE_V2_STAGE2_SCHEMA_VERSION,
        "routing_version": decision.routing_policy_version,
        "messages": messages,
    }


def _old_section_requests(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
) -> dict[str, dict[str, Any]]:
    old_router = CanaryRouter(executor.policy)
    policy = executor.policy.profile(TaskType.LITERATURE_SECTION_MAP)
    soft_target = policy.soft_input_target_tokens or 12_000
    if _structurally_ambiguous(artifact):
        soft_target = min(soft_target, 3_000)
    prompt = _prompt(settings, "section_map")
    found: dict[str, dict[str, Any]] = {}
    for index, (blocks, text) in enumerate(_block_context_batches(artifact, soft_target)):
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
        payload = {
            "document_id": artifact.source_document.document_id,
            "blocks": text,
            "recovery_branch": "normal",
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        decision = old_router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(messages, SectionMapResponse),
        )
        request_sha = _hash_payload(request)
        found[request_sha] = {
            "batch_index": index,
            "block_ids": [block.block_id for block in blocks],
            "page_indices": sorted({block.page_index for block in blocks}),
        }
    return found


def _progress_children(
    stage2_dir: Path,
    artifact: ParsedDocumentArtifact,
    raw_by_request: dict[str, dict[str, Any]],
    old_requests: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], set[str]]:
    path = stage2_dir / "section_map_batch_progress.json"
    if not path.is_file():
        return [], set()
    payload = json.loads(path.read_text(encoding="utf-8"))
    known_blocks = {block.block_id for block in artifact.blocks if block.raw_text.strip()}
    known_evidence = {evidence_id_for_source(block_id) for block_id in known_blocks}
    rows: list[dict[str, Any]] = []
    covered: set[str] = set()
    for batch_key, saved in sorted((payload.get("completed_batches") or {}).items()):
        block_ids = list(saved.get("block_ids") or [])
        matching_request = next(
            (
                request_sha
                for request_sha, contract in old_requests.items()
                if contract["block_ids"] == block_ids
            ),
            None,
        )
        raw = raw_by_request.get(str(matching_request)) if matching_request else None
        reasons: list[str] = []
        if len(block_ids) != len(set(block_ids)) or set(block_ids) - known_blocks:
            reasons.append("checkpoint_block_scope_invalid")
        if raw is None:
            reasons.append("raw_response_or_request_identity_missing")
        else:
            try:
                parsed = SectionMapResponse.model_validate_json(raw["raw_final_content"])
                returned = [
                    block_id for section in parsed.sections for block_id in section.source_block_ids
                ]
                evidence = {
                    evidence_id
                    for section in parsed.sections
                    for evidence_id in section.evidence_ids
                }
                if returned != list(dict.fromkeys(returned)):
                    reasons.append("raw_response_duplicate_block_ids")
                if set(returned) != set(block_ids):
                    reasons.append("raw_response_block_coverage_mismatch")
                if evidence - known_evidence:
                    reasons.append("raw_response_unknown_evidence")
            except ValueError as exc:
                reasons.append(f"raw_response_schema_invalid:{type(exc).__name__}")
        reusable = not reasons
        if reusable:
            covered.update(block_ids)
        rows.append(
            {
                "batch_key": batch_key,
                "request_sha256": matching_request,
                "raw_content_sha256": raw.get("raw_content_sha256") if raw else None,
                "block_ids": block_ids,
                "record_count": len(saved.get("sections") or []),
                "payload_sha256": _hash_payload(saved),
                "status": "migrated_validated_child" if reusable else "cache_incompatible",
                "reasons": reasons,
            }
        )
    return rows, covered


def _lexical_boundary(block: SourceBlock, document_type: DocumentType) -> bool:
    text = " ".join(block.raw_text.split())
    folded = text.casefold()
    if block.block_type.value in {
        "heading",
        "example",
        "comparative_example",
        "preparation_example",
    } and not re.search(r"\.{5,}|…{3,}", text):
        return True
    patterns = (
        (
            r"^(abstract|introduction|experimental|materials|results and discussion|"
            r"conclusions?|references)\b"
        ),
        r"^(摘要|关键词|引言|实验部分|结果与讨论|本章小结|结论|参考文献|发明内容|具体实施方式|权利要求)",
        r"^\[\d{4}\]\s*(实施例|对比例)",
        r"^(实施例|对比例)\s*\d+",
    )
    if any(re.search(pattern, folded, re.IGNORECASE) for pattern in patterns):
        return True
    if document_type == DocumentType.PATENT and re.match(r"^\[\d{4}\]", text):
        return any(marker in text for marker in ("实施例", "对比例", "性能进行测试"))
    return False


def build_section_segments(
    artifact: ParsedDocumentArtifact,
    *,
    excluded_block_ids: set[str],
) -> list[dict[str, Any]]:
    """Create deterministic contiguous segments covering every remaining block once."""

    nonempty = [block for block in artifact.blocks if block.raw_text.strip()]
    positions = {block.block_id: index for index, block in enumerate(nonempty)}
    remaining = [block for block in nonempty if block.block_id not in excluded_block_ids]
    if not remaining:
        return []
    runs: list[list[SourceBlock]] = []
    current: list[SourceBlock] = []
    previous = -2
    for block in remaining:
        position = positions[block.block_id]
        if current and position != previous + 1:
            runs.append(current)
            current = []
        current.append(block)
        previous = position
    if current:
        runs.append(current)
    segments: list[list[SourceBlock]] = []
    for run in runs:
        current = []
        current_tokens = 0
        for block in run:
            line_tokens = estimate_tokens(_block_context_line(block))
            boundary = bool(current) and _lexical_boundary(
                block, artifact.source_document.document_type
            )
            if boundary or (current and current_tokens + line_tokens > 12_000):
                segments.append(current)
                current = []
                current_tokens = 0
            current.append(block)
            current_tokens += line_tokens
        if current:
            segments.append(current)
    result: list[dict[str, Any]] = []
    for blocks in segments:
        descriptor = {
            "document_id": artifact.source_document.document_id,
            "block_ids": [block.block_id for block in blocks],
            "first_ordinal": positions[blocks[0].block_id],
            "last_ordinal": positions[blocks[-1].block_id],
        }
        segment_id = f"SEG-{_hash_payload(descriptor)[:20].upper()}"
        result.append(
            {
                "segment_id": segment_id,
                "block_ids": descriptor["block_ids"],
                "first_ordinal": descriptor["first_ordinal"],
                "last_ordinal": descriptor["last_ordinal"],
                "page_indices": sorted(
                    page for page in {block.page_index for block in blocks} if page is not None
                ),
                "evidence_ids": [evidence_id_for_source(block.block_id) for block in blocks],
                "heading": blocks[0].raw_text[:300],
                "text": "\n\n".join(_block_context_line(block) for block in blocks),
            }
        )
    flattened = [block_id for segment in result for block_id in segment["block_ids"]]
    expected = [block.block_id for block in remaining]
    if flattened != expected or len(flattened) != len(set(flattened)):
        raise RuntimeError("section-map-packing-v2 lost or duplicated source blocks")
    return result


T = TypeVar("T")


def _greedy_units(
    items: list[T],
    *,
    freeze: Callable[[list[T], int], dict[str, Any]],
    max_items: int,
) -> list[dict[str, Any]]:
    units: list[dict[str, Any]] = []
    pending: list[T] = []
    for item in items:
        trial = [*pending, item]
        try:
            freeze(trial, len(units))
        except RuntimeError:
            if not pending:
                raise
            units.append(freeze(pending, len(units)))
            pending = [item]
        else:
            if len(trial) > max_items:
                units.append(freeze(pending, len(units)))
                pending = [item]
            else:
                pending = trial
    if pending:
        units.append(freeze(pending, len(units)))
    return units


def _section_units(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prompt = _prompt(settings, "section_map_v2")

    def freeze(items: list[dict[str, Any]], index: int) -> dict[str, Any]:
        execution_id = f"S2R2-SECTION-{artifact.source_document.document_id}-{index + 1:03d}"
        payload = {
            "document_id": artifact.source_document.document_id,
            "packing_version": PACKING_VERSION,
            "segments": items,
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        context = TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_canonical_bytes(payload)) // 3),
            page_count=len({page for item in items for page in item["page_indices"]}),
            table_count=len(artifact.tables),
            has_ambiguous_fields=artifact.source_document.document_type
            in {DocumentType.PATENT, DocumentType.MASTER_THESIS, DocumentType.DOCTORAL_THESIS},
            risk_level=RiskLevel.MEDIUM,
            metadata={"packing_version": PACKING_VERSION},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=SectionSegmentLabelBatch,
            prompt_version=PROMPT_VERSION,
            worst_case_output_tokens=400 + 270 * len(items),
        )
        return {
            "execution_id": execution_id,
            "stage": "section_map",
            "target_ids": [item["segment_id"] for item in items],
            "block_ids": [block_id for item in items for block_id in item["block_ids"]],
            **contract,
        }

    return _greedy_units(segments, freeze=freeze, max_items=20)


def _classification_units(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
    segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    prompt = _prompt(settings, "chunk_classification")
    chunk_targets = [
        {
            "chunk_id": f"CHK-R2-{item['segment_id'][4:]}",
            "text": item["text"],
            "section_roles": [],
            "evidence_ids": item["evidence_ids"],
            "table_cells": [],
            "block_ids": item["block_ids"],
        }
        for item in segments
    ]

    def freeze(items: list[dict[str, Any]], index: int) -> dict[str, Any]:
        execution_id = f"S2R2-CLASSIFY-{artifact.source_document.document_id}-{index + 1:03d}"
        payload = {
            "chunks": [
                {key: value for key, value in item.items() if key != "block_ids"} for item in items
            ]
        }
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        context = TaskContext(
            task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_canonical_bytes(payload)) // 3),
            has_ambiguous_fields=True,
            has_cross_table_context=False,
            risk_level=RiskLevel.MEDIUM,
            metadata={"packing_version": CLASSIFICATION_PACKING_VERSION},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=ChunkClassificationBatch,
            prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
            worst_case_output_tokens=300 + 520 * len(items),
        )
        return {
            "execution_id": execution_id,
            "stage": "chunk_classification",
            "target_ids": [item["chunk_id"] for item in items],
            "block_ids": [block_id for item in items for block_id in item["block_ids"]],
            **contract,
        }

    units = _greedy_units(chunk_targets, freeze=freeze, max_items=10)
    if len(units) > 1 and len(units[-1]["target_ids"]) < 6:
        sizes = [len(unit["target_ids"]) for unit in units]
        needed = 6 - sizes[-1]
        if sizes[-2] - needed >= 6:
            sizes[-2] -= needed
            sizes[-1] += needed
            rebuilt: list[dict[str, Any]] = []
            offset = 0
            for size in sizes:
                rebuilt.append(freeze(chunk_targets[offset : offset + size], len(rebuilt)))
                offset += size
            units = rebuilt
    for unit in units:
        count = len(unit["target_ids"])
        unit["preferred_chunk_batch_size_met"] = 6 <= count <= 10
    return units


def _table_units(
    settings: Settings,
    artifact: ParsedDocumentArtifact,
    executor: RoutedExecutor,
) -> list[dict[str, Any]]:
    prompt = _prompt(settings, "table_semantics")
    tables = [_table_semantics_payload(table) for table in artifact.tables]

    def freeze(items: list[dict[str, Any]], index: int) -> dict[str, Any]:
        execution_id = f"S2R2-TABLE-{artifact.source_document.document_id}-{index + 1:03d}"
        payload = {"document_id": artifact.source_document.document_id, "tables": items}
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        ambiguous = any(item.get("review_issues") for item in items)
        context = TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            complexity=TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE,
            document_id=artifact.source_document.document_id,
            document_type=artifact.source_document.document_type.value,
            language=artifact.source_document.language.value,
            input_token_estimate=max(1, len(_canonical_bytes(payload)) // 3),
            table_count=len(items),
            has_ambiguous_fields=ambiguous,
            risk_level=RiskLevel.MEDIUM if ambiguous else RiskLevel.LOW,
            metadata={"packing_version": CLASSIFICATION_PACKING_VERSION},
        )
        contract = _request_contract(
            executor,
            context=context,
            messages=messages,
            response_model=TableSemanticClassificationBatch,
            prompt_version=TABLE_SEMANTICS_PROMPT_VERSION,
            worst_case_output_tokens=300 + 650 * len(items),
        )
        return {
            "execution_id": execution_id,
            "stage": "table_classification",
            "target_ids": [str(item["table_id"]) for item in items],
            "block_ids": [],
            **contract,
        }

    return _greedy_units(tables, freeze=freeze, max_items=8) if tables else []


def _profile_validation(
    document_id: str,
    artifact: ParsedDocumentArtifact,
    captures: list[dict[str, Any]],
) -> tuple[dict[str, Any], set[str]]:
    candidates = [
        capture
        for capture in captures
        if capture["route"].get("task_type") in {"literature_document_profile", "json_repair"}
    ]
    usable: set[str] = set()
    rows = []
    for capture in candidates:
        reasons = []
        try:
            profile = Stage2DocumentProfile.model_validate_json(capture["raw_final_content"])
            _validate_profile_evidence(profile, artifact)
        except ValueError as exc:
            reasons.append(f"schema_or_evidence_invalid:{type(exc).__name__}")
        if not reasons:
            usable.add(str(capture["canonical_request_sha256"]))
        rows.append(
            {
                "request_sha256": capture["canonical_request_sha256"],
                "task_type": capture["route"].get("task_type"),
                "raw_content_sha256": capture["raw_content_sha256"],
                "status": (
                    "migrated_validated_structured_repair"
                    if not reasons and capture["route"].get("task_type") == "json_repair"
                    else "migrated_validated_profile"
                    if not reasons
                    else "cache_incompatible"
                ),
                "reasons": reasons,
            }
        )
    if not usable:
        return {"document_id": document_id, "profile_complete": False, "candidates": rows}, set()
    preferred = next(
        (row for row in rows if row["status"] == "migrated_validated_profile"),
        next(row for row in rows if row["status"].startswith("migrated_validated")),
    )
    return {
        "document_id": document_id,
        "profile_complete": True,
        "selected_request_sha256": preferred["request_sha256"],
        "selected_status": preferred["status"],
        "candidates": rows,
    }, {str(preferred["request_sha256"])}


def _routing_rows_for_captures(
    routing_path: Path,
    captures: list[dict[str, Any]],
) -> dict[str, dict[str, str]]:
    """Match successful usage rows to raw captures by task and timestamp order."""

    if not routing_path.is_file():
        return {}
    with routing_path.open(encoding="utf-8", newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if row.get("success") == "True"]
    matched: dict[str, dict[str, str]] = {}
    tasks = sorted({str(capture.get("route", {}).get("task_type")) for capture in captures})
    for task in tasks:
        task_captures = sorted(
            (
                capture
                for capture in captures
                if str(capture.get("route", {}).get("task_type")) == task
            ),
            key=lambda capture: str(capture.get("received_timestamp") or ""),
        )
        task_rows = sorted(
            (row for row in rows if str(row.get("task_type")) == task),
            key=lambda row: str(row.get("created_at") or ""),
        )
        if len(task_captures) != len(task_rows):
            continue
        for capture, row in zip(task_captures, task_rows, strict=True):
            matched[str(capture["canonical_request_sha256"])] = row
    return matched


def _plan_document(
    settings: Settings,
    document: dict[str, Any],
    r1_root: Path,
) -> dict[str, Any]:
    document_id = str(document["document_id"])
    service = Stage2PipelineService(settings)
    entry, source_path = service._source_entry(settings.literature_v2_manifest_path, document_id)
    artifact = service._load_or_parse(entry)
    executor = _executor(
        settings.model_copy(
            update={
                "deepseek_routing_cache_dir": r1_root / "cache" / document_id,
                "deepseek_routing_usage_path": (
                    r1_root / "routing" / document_id / "routing_usage.csv"
                ),
            }
        )
    )
    captures = _load_raw_captures(r1_root, document_id)
    raw_by_request = {str(capture["canonical_request_sha256"]): capture for capture in captures}
    old_requests = _old_section_requests(settings, artifact, executor)
    stage2_dir = settings.literature_v2_stage2_root / "real" / document_id
    children, reusable_blocks = _progress_children(
        stage2_dir, artifact, raw_by_request, old_requests
    )
    profile, reusable_profile_requests = _profile_validation(document_id, artifact, captures)
    segments = build_section_segments(artifact, excluded_block_ids=reusable_blocks)
    classification_segments = build_section_segments(
        artifact,
        excluded_block_ids=set(),
    )
    section_units = _section_units(settings, artifact, executor, segments)
    table_units = _table_units(settings, artifact, executor)
    classification_units = _classification_units(
        settings,
        artifact,
        executor,
        classification_segments,
    )
    units = [*section_units, *table_units, *classification_units]
    request_ids = [str(unit["canonical_request_sha256"]) for unit in units]
    cache_keys = [str(unit["cache_key"]) for unit in units]
    if len(request_ids) != len(set(request_ids)) or len(cache_keys) != len(set(cache_keys)):
        raise RuntimeError(f"R2 request/cache identity collision: {document_id}")
    reusable_child_requests = {
        str(row["request_sha256"])
        for row in children
        if row["status"] == "migrated_validated_child"
    }
    reusable_requests = reusable_profile_requests | reusable_child_requests
    returned_by_request: dict[str, list[str]] = {}
    request_inventory: list[dict[str, Any]] = []
    response_inventory: list[dict[str, Any]] = []
    routing = _routing_rows_for_captures(
        r1_root / "routing" / document_id / "routing_usage.csv",
        captures,
    )
    for capture in captures:
        request_sha = str(capture["canonical_request_sha256"])
        task = str(capture["route"].get("task_type"))
        parsed_status = "not_applicable"
        returned: list[str] = []
        duplicates: list[str] = []
        schema_valid = False
        if task == "literature_section_map":
            try:
                parsed = SectionMapResponse.model_validate_json(capture["raw_final_content"])
                returned = [
                    block_id for section in parsed.sections for block_id in section.source_block_ids
                ]
                duplicates = sorted(
                    block_id for block_id, count in Counter(returned).items() if count > 1
                )
                schema_valid = True
                parsed_status = "valid"
            except ValueError:
                parsed_status = "schema_invalid"
        elif task in {"literature_document_profile", "json_repair"}:
            try:
                Stage2DocumentProfile.model_validate_json(capture["raw_final_content"])
                schema_valid = True
                parsed_status = "valid"
            except ValueError:
                parsed_status = "schema_invalid"
        returned_by_request[request_sha] = returned
        original = old_requests.get(request_sha)
        expected = list(original["block_ids"]) if original else []
        missing = sorted(set(expected) - set(returned)) if expected else []
        extra = sorted(set(returned) - set(expected)) if expected else []
        disposition = (
            "migrated_validated_child" if request_sha in reusable_requests else "cache_incompatible"
        )
        request_inventory.append(
            {
                "document_id": document_id,
                "stage": "stage2",
                "task": task,
                "execution_unit_id": capture["execution_unit_id"],
                "canonical_request_sha256": request_sha,
                "cache_key": capture["cache_key"],
                "prompt_version": (
                    PROFILE_PROMPT_VERSION
                    if task == "literature_document_profile"
                    else SECTION_MAP_PROMPT_VERSION
                    if task == "literature_section_map"
                    else "inline-json-repair-v1"
                ),
                "schema_version": LITERATURE_V2_STAGE2_SCHEMA_VERSION,
                "routing_version": capture["route"].get("routing_policy_version"),
                "model": capture["model"],
                "model_tier": capture["route"].get("model_tier"),
                "thinking": (capture.get("thinking") or {}).get("mode", "disabled"),
                "serialized_input_tokens": int(
                    (routing.get(request_sha) or {}).get("full_request_token_estimate") or 0
                ),
                "billed_input_tokens": int(capture["provider_usage"].get("input_tokens") or 0),
                "output_tokens": int(capture["provider_usage"].get("output_tokens") or 0),
                "block_ids": expected,
                "page_indices": original.get("page_indices", []) if original else [],
                "checkpoint_status": (
                    "completed_child" if request_sha in reusable_child_requests else "not_completed"
                ),
                "reuse_disposition": disposition,
            }
        )
        response_inventory.append(
            {
                "document_id": document_id,
                "execution_unit_id": capture["execution_unit_id"],
                "canonical_request_sha256": request_sha,
                "raw_artifact_path": (
                    Path(capture["_path"]).relative_to(settings.project_root).as_posix()
                ),
                "raw_artifact_sha256": _sha(Path(capture["_path"])),
                "raw_content_sha256": capture["raw_content_sha256"],
                "finish_reason": capture["finish_reason"],
                "reasoning_only": not bool(str(capture["raw_final_content"]).strip()),
                "schema_validation": parsed_status,
                "returned_block_ids": returned,
                "missing_block_ids": missing,
                "extra_block_ids": extra,
                "duplicate_block_ids": duplicates,
                "reuse_disposition": disposition,
                "schema_valid": schema_valid,
            }
        )
    all_blocks = [block.block_id for block in artifact.blocks if block.raw_text.strip()]
    coverage_rows = [
        {
            "document_id": document_id,
            "block_id": block.block_id,
            "page_index": block.page_index,
            "block_type": block.block_type.value,
            "r1_disposition": (
                "covered_by_migrated_validated_child"
                if block.block_id in reusable_blocks
                else "remaining_for_r2"
            ),
        }
        for block in artifact.blocks
        if block.raw_text.strip()
    ]
    exact_input = sum(int(unit["serialized_input_tokens"]) for unit in units)
    worst_output = sum(int(unit["worst_case_output_tokens"]) for unit in units)
    missing_repair_reserve = max(1, math.ceil(len(section_units) * 0.2))
    structured_repair_reserve = 1
    repair_calls = missing_repair_reserve + structured_repair_reserve
    average_input = math.ceil(exact_input / max(1, len(units)))
    repair_input = repair_calls * average_input
    incremental_input_cap = math.ceil((exact_input + repair_input) * 1.35)
    incremental_output_cap = worst_output + repair_calls * 6_000
    baseline = R1_BASELINES[document_id]
    incremental_calls = len(units) + repair_calls + TRANSPORT_RESERVE
    route_distribution = dict(
        sorted(Counter(f"{u['model_tier']}/{u['thinking']}" for u in units).items())
    )
    snapshot = {
        "version": VERSION,
        "document_id": document_id,
        "source_path": source_path.relative_to(settings.project_root).as_posix(),
        "source_sha256": _sha(source_path),
        "manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "parser_version": artifact.parser_version,
        "parse_status": artifact.summary.status.value,
        "page_count": len(artifact.pages),
        "block_count": len(all_blocks),
        "table_count": len(artifact.tables),
        "block_set_sha256": _hash_payload(all_blocks),
        "r1_stage2_checkpoint_sha256": _sha(stage2_dir / "stage2_checkpoint.json"),
        "r1_document_ledger_sha256": _sha(r1_root / "ledgers" / f"{document_id}.json"),
        "r1_routing_log_sha256": _sha(r1_root / "routing" / document_id / "routing_usage.csv"),
        "r1_raw_response_set_sha256": _hash_payload(
            {Path(row["_path"]).name: _sha(Path(row["_path"])) for row in captures}
        ),
    }
    output_feasibility = {
        "version": VERSION,
        "document_id": document_id,
        "all_provider_ready": all(
            bool(unit["within_effective_limit"])
            and int(unit["serialized_input_tokens"]) <= PREFERRED_MAX_INPUT
            and int(unit["worst_case_output_tokens"]) < MAX_WORST_OUTPUT
            for unit in units
        ),
        "preferred_input_range": [PREFERRED_MIN_INPUT, PREFERRED_MAX_INPUT],
        "units": [
            {
                key: unit[key]
                for key in (
                    "execution_id",
                    "stage",
                    "serialized_input_tokens",
                    "worst_case_output_tokens",
                    "effective_input_limit",
                    "within_effective_limit",
                    "within_planning_target",
                )
            }
            for unit in units
        ],
    }
    reuse_validation = {
        "version": VERSION,
        "document_id": document_id,
        "existing_final_response_count": len(captures),
        "profile": profile,
        "section_children": children,
        "reusable_response_count": len(reusable_requests),
        "invalid_response_count": len(captures) - len(reusable_requests),
        "covered_blocks": len(reusable_blocks),
        "remaining_blocks": len(all_blocks) - len(reusable_blocks),
        "avoided_new_calls": len(reusable_requests),
    }
    budget = {
        "version": VERSION,
        "document_id": document_id,
        "sunk_r1_usage": {
            "billable_calls": baseline[0],
            "input_tokens": baseline[1],
            "output_tokens": baseline[2],
            "semantic_calls": baseline[3],
            "transport_attempts": baseline[4],
        },
        "r2_execution_calls": len(units),
        "missing_block_repair_reserve": missing_repair_reserve,
        "structured_output_repair_reserve": structured_repair_reserve,
        "transport_reserve": TRANSPORT_RESERVE,
        "r2_incremental_max_calls": incremental_calls,
        "exact_serialized_input_tokens": exact_input,
        "input_with_1_35_and_repair_reserve": incremental_input_cap,
        "worst_case_output_tokens_with_repair_reserve": incremental_output_cap,
        "recommended_cumulative_hard_limits": {
            "billable_calls": baseline[0] + incremental_calls,
            "input_tokens": baseline[1] + incremental_input_cap,
            "output_tokens": baseline[2] + incremental_output_cap,
        },
        "route_distribution": route_distribution,
        "pro_high_calls": 0,
        "average_exact_input_per_execution_call": average_input,
    }
    proposal = {
        "version": VERSION,
        "document_id": document_id,
        "input_snapshot_sha256": _hash_payload(snapshot),
        "packing_version": PACKING_VERSION,
        "classification_packing_version": CLASSIFICATION_PACKING_VERSION,
        "profile_units": 0 if profile["profile_complete"] else 1,
        "section_map_units": len(section_units),
        "table_classification_units": len(table_units),
        "chunk_classification_units": len(classification_units),
        "execution_unit_count": len(units),
        "execution_unit_ids": [unit["execution_id"] for unit in units],
        "canonical_request_set_sha256": _hash_payload(
            [
                [unit["execution_id"], unit["canonical_request_sha256"], unit["cache_key"]]
                for unit in units
            ]
        ),
        "reusable_response_count": len(reusable_requests),
        "covered_block_count": len(reusable_blocks),
        "remaining_block_count": len(all_blocks) - len(reusable_blocks),
        "route_distribution": route_distribution,
        "pro_high_calls": 0,
        "provider_calls_during_planning": 0,
    }
    return {
        "snapshot": snapshot,
        "request_inventory": request_inventory,
        "response_inventory": response_inventory,
        "coverage_rows": coverage_rows,
        "reusable_children": children,
        "remaining_coverage": [
            row for row in coverage_rows if row["r1_disposition"] == "remaining_for_r2"
        ],
        "segments": segments,
        "classification_segments": classification_segments,
        "units": units,
        "output_feasibility": output_feasibility,
        "reuse_validation": reuse_validation,
        "budget": budget,
        "proposal": proposal,
    }


def _build(settings: Settings) -> dict[str, Any]:
    root = settings.project_root
    r1_root = root / R1_ROOT_REL
    baseline_aggregate = json.loads(
        (r1_root / "canary_aggregate_ledger.json").read_text(encoding="utf-8")
    )
    if any(
        int(baseline_aggregate[key]) != value
        for key, value in {
            "billable_calls": 48,
            "input_tokens": 218_657,
            "output_tokens": 83_902,
        }.items()
    ):
        raise RuntimeError("R1 aggregate ledger baseline changed")
    r1_hashes_before = _tree_hashes(r1_root)
    documents = [_plan_document(settings, document, r1_root) for document in DOCUMENTS]
    r1_hashes_after = _tree_hashes(r1_root)
    if r1_hashes_before != r1_hashes_after:
        raise RuntimeError("R1 frozen tree changed during zero-call planning")
    all_requests = [row for document in documents for row in document["request_inventory"]]
    all_responses = [row for document in documents for row in document["response_inventory"]]
    all_coverage = [row for document in documents for row in document["coverage_rows"]]
    all_reuse = [
        {
            "document_id": document["proposal"]["document_id"],
            **row,
        }
        for document in documents
        for row in document["reusable_children"]
        if row["status"] == "migrated_validated_child"
    ]
    all_remaining = [row for document in documents for row in document["remaining_coverage"]]
    aggregate_budget = {
        "version": VERSION,
        "sunk_r1_usage": {
            "billable_calls": 48,
            "input_tokens": 218_657,
            "output_tokens": 83_902,
        },
        "r1_original_hard_cap": AGGREGATE_CAP,
        "documents": {
            document["proposal"]["document_id"]: document["budget"] for document in documents
        },
        "r2_incremental": {
            "billable_calls": sum(
                int(document["budget"]["r2_incremental_max_calls"]) for document in documents
            ),
            "input_tokens": sum(
                int(document["budget"]["input_with_1_35_and_repair_reserve"])
                for document in documents
            ),
            "output_tokens": sum(
                int(document["budget"]["worst_case_output_tokens_with_repair_reserve"])
                for document in documents
            ),
        },
        "provider_calls_during_planning": 0,
    }
    sunk_usage = cast(dict[str, Any], aggregate_budget["sunk_r1_usage"])
    incremental_usage = cast(dict[str, Any], aggregate_budget["r2_incremental"])
    aggregate_budget["recommended_cumulative_hard_limits"] = {
        key: int(sunk_usage[key]) + int(incremental_usage[key])
        for key in ("billable_calls", "input_tokens", "output_tokens")
    }
    aggregate_plan = {
        "version": VERSION,
        "document_order": [str(row["document_id"]) for row in DOCUMENTS],
        "documents": [document["proposal"] for document in documents],
        "execution_unit_count": sum(
            int(document["proposal"]["execution_unit_count"]) for document in documents
        ),
        "execution_id_set_sha256": _hash_payload(
            [unit["execution_id"] for document in documents for unit in document["units"]]
        ),
        "canonical_request_set_sha256": _hash_payload(
            [
                [unit["execution_id"], unit["canonical_request_sha256"], unit["cache_key"]]
                for document in documents
                for unit in document["units"]
            ]
        ),
        "route_distribution": dict(
            sorted(
                Counter(
                    f"{unit['model_tier']}/{unit['thinking']}"
                    for document in documents
                    for unit in document["units"]
                ).items()
            )
        ),
        "pro_high_calls": 0,
        "provider_calls_during_planning": 0,
    }
    scale_root = root / "data/real_data/literature/11_scale_readiness"
    frozen_plan_files = [
        scale_root / "canary_batch_execution_plan.json",
        scale_root / "canary_batch_budget_proposal.json",
        scale_root / "canary_batch_stability_proof.json",
        r1_root / "canary_batch_budget_approval.json",
        r1_root / "canary_blocked_document_matrix.json",
        r1_root / "canary_batch_execution_report.json",
    ]
    blocked_matrix = json.loads(
        (r1_root / "canary_blocked_document_matrix.json").read_text(encoding="utf-8")
    )
    forensics = {
        "version": VERSION,
        "r1_root": R1_ROOT_REL.as_posix(),
        "r1_tree_sha256": _hash_payload(r1_hashes_before),
        "frozen_artifact_sha256": {
            path.relative_to(root).as_posix(): _sha(path) for path in frozen_plan_files
        },
        "corpus_manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "aggregate_ledger": baseline_aggregate,
        "final_response_count": len(all_responses),
        "raw_capture_complete": len(all_responses) == 47,
        "blocked_document_matrix": blocked_matrix,
        "failure_root_cause": {
            "LIT-BE96EA1BB581": (
                "section-map recovery fragmentation consumed the document call cap; "
                "no completed child had complete immutable request/block coverage"
            ),
            "PAT-7A94C83A6C17": (
                "primary profile used a nested object array where the frozen scalar/list[str] "
                "field contract required strings; the separate structured repair is valid"
            ),
            "LIT-E41A64C91F28": (
                "small section-map batches plus incomplete/duplicate block coverage consumed "
                "the call cap before classification and artifact completion"
            ),
        },
        "documents": {
            document["proposal"]["document_id"]: {
                "request_count": len(document["request_inventory"]),
                "reusable_response_count": document["reuse_validation"]["reusable_response_count"],
                "invalid_response_count": document["reuse_validation"]["invalid_response_count"],
                "covered_blocks": document["reuse_validation"]["covered_blocks"],
                "remaining_blocks": document["reuse_validation"]["remaining_blocks"],
            }
            for document in documents
        },
        "provider_calls_during_forensics": 0,
    }
    return {
        "documents": documents,
        "request_inventory": all_requests,
        "response_inventory": all_responses,
        "coverage": all_coverage,
        "reuse_matrix": all_responses,
        "reusable_children": all_reuse,
        "remaining_coverage": all_remaining,
        "forensics": forensics,
        "aggregate_plan": aggregate_plan,
        "aggregate_budget": aggregate_budget,
        "r1_hashes": r1_hashes_before,
    }


def _patent_adjudication(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    r1_root = settings.project_root / R1_ROOT_REL
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(settings.literature_v2_manifest_path, "PAT-7A94C83A6C17")
    artifact = service._load_or_parse(entry)
    known = {
        evidence_id_for_source(block.block_id)
        for block in artifact.blocks
        if block.raw_text.strip()
    }
    captures = _load_raw_captures(r1_root, entry.document_id)
    primary = next(
        capture
        for capture in captures
        if capture["route"].get("task_type") == "literature_document_profile"
    )
    runs = [
        validate_singleton_profile_array(
            str(primary["raw_final_content"]), known_evidence_ids=known
        )[1]
        for _ in range(3)
    ]
    hashes = [_hash_payload(run) for run in runs]
    if len(set(hashes)) != 1:
        raise RuntimeError("patent singleton-array adjudication is not stable")
    adjudication = {
        "version": PROFILE_COMPAT_VERSION,
        "document_id": entry.document_id,
        "primary_raw_artifact_path": Path(primary["_path"])
        .relative_to(settings.project_root)
        .as_posix(),
        "primary_raw_artifact_sha256": _sha(Path(primary["_path"])),
        "three_run_result_sha256": hashes,
        "stable": True,
        "result": runs[0],
        "provider_calls": 0,
    }
    sidecar = {
        "version": PROFILE_COMPAT_VERSION,
        "document_id": entry.document_id,
        "status": "not_applicable",
        "reason": runs[0]["reason"],
        "raw_content_sha256": primary["raw_content_sha256"],
        "semantic_fields_changed": False,
        "cache_written": False,
        "provider_calls": 0,
    }
    return adjudication, sidecar


def plan(*, output_root: Path | None = None) -> dict[str, Any]:
    settings = Settings(project_root=_root())
    destination = output_root or settings.project_root / R2_ROOT_REL
    builds = [_build(settings) for _ in range(3)]
    stable_payloads = [
        {
            "documents": build["documents"],
            "request_inventory": build["request_inventory"],
            "response_inventory": build["response_inventory"],
            "coverage": build["coverage"],
            "reuse_matrix": build["reuse_matrix"],
            "reusable_children": build["reusable_children"],
            "remaining_coverage": build["remaining_coverage"],
            "forensics": build["forensics"],
            "aggregate_plan": build["aggregate_plan"],
            "aggregate_budget": build["aggregate_budget"],
        }
        for build in builds
    ]
    run_hashes = [_hash_payload(payload) for payload in stable_payloads]
    if len(set(run_hashes)) != 1:
        raise RuntimeError("three Stage 2 R2 replans are not byte-stable")
    build = builds[0]
    adjudication, compatibility = _patent_adjudication(settings)
    _write_once(destination / "stage2_r1_forensics.json", _canonical_bytes(build["forensics"]))
    _write_once(
        destination / "stage2_r1_request_inventory.jsonl", _jsonl_bytes(build["request_inventory"])
    )
    _write_once(
        destination / "stage2_r1_response_inventory.jsonl",
        _jsonl_bytes(build["response_inventory"]),
    )
    _write_once(destination / "stage2_r1_block_coverage.jsonl", _jsonl_bytes(build["coverage"]))
    _write_once(
        destination / "stage2_r1_to_r2_reuse_matrix.jsonl", _jsonl_bytes(build["reuse_matrix"])
    )
    _write_once(
        destination / "stage2_r2_reusable_children.jsonl", _jsonl_bytes(build["reusable_children"])
    )
    _write_once(
        destination / "stage2_r2_remaining_coverage.jsonl",
        _jsonl_bytes(build["remaining_coverage"]),
    )
    _write_once(
        destination / "patent_profile_singleton_array_adjudication.json",
        _canonical_bytes(adjudication),
    )
    _write_once(
        destination / "patent_profile_compatibility_sidecar.json", _canonical_bytes(compatibility)
    )
    document_hashes: dict[str, Any] = {}
    for document in build["documents"]:
        document_id = str(document["proposal"]["document_id"])
        output = destination / document_id
        artifacts = {
            "stage2_r2_input_snapshot.json": _canonical_bytes(document["snapshot"]),
            "stage2_r2_execution_units.jsonl": _jsonl_bytes(document["units"]),
            "stage2_r2_output_feasibility.json": _canonical_bytes(document["output_feasibility"]),
            "stage2_r2_reuse_validation.json": _canonical_bytes(document["reuse_validation"]),
            "stage2_r2_budget_proposal.json": _canonical_bytes(document["budget"]),
        }
        hashes = {name: _write_once(output / name, data) for name, data in artifacts.items()}
        stability = {
            "version": VERSION,
            "document_id": document_id,
            "three_replan_payload_sha256": run_hashes,
            "stable": True,
            "artifact_sha256": hashes,
            "provider_calls": 0,
        }
        hashes["stage2_r2_stability_proof.json"] = _write_once(
            output / "stage2_r2_stability_proof.json", _canonical_bytes(stability)
        )
        document_hashes[document_id] = hashes
    plan_sha = _write_once(
        destination / "canary_stage2_r2_execution_plan.json",
        _canonical_bytes(build["aggregate_plan"]),
    )
    budget_sha = _write_once(
        destination / "canary_stage2_r2_budget_proposal.json",
        _canonical_bytes(build["aggregate_budget"]),
    )
    stability = {
        "version": VERSION,
        "stable": True,
        "three_replan_payload_sha256": run_hashes,
        "execution_plan_sha256": plan_sha,
        "budget_proposal_sha256": budget_sha,
        "document_artifact_sha256": document_hashes,
        "r1_tree_sha256_unchanged": _hash_payload(build["r1_hashes"]),
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    stability_sha = _write_once(
        destination / "canary_stage2_r2_stability_proof.json",
        _canonical_bytes(stability),
    )
    return {
        "status": "planned",
        "version": VERSION,
        "execution_plan_sha256": plan_sha,
        "budget_proposal_sha256": budget_sha,
        "stability_proof_sha256": stability_sha,
        "aggregate_plan": build["aggregate_plan"],
        "aggregate_budget": build["aggregate_budget"],
        "provider_calls": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan",))
    parser.parse_args()
    try:
        payload = plan()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
