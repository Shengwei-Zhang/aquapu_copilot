"""Bounded empty-completion recovery for Stage 2 section maps."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Sequence
from typing import Any

from backend.domain.literature_v2 import (
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    SourceBlock,
)
from backend.llm.empty_completion import EmptyCompletionClass, EmptyCompletionError
from backend.llm.routing.models import RoutedExecutionResult, TaskContext
from backend.services.literature.stage2_chunking import (
    estimate_tokens,
    evidence_id_for_source,
)

SECTION_MAP_RECOVERY_POLICY_VERSION = "section-map-empty-recovery-v3"
_EMPTY_RETRY_BACKOFF_SECONDS = 1.5
MAX_SECTION_MAP_SPLIT_DEPTH = 3


class SectionMapRecoveryExhausted(RuntimeError):
    """Raised when the bounded recovery chain cannot produce a valid map."""


class ProviderBlockedError(RuntimeError):
    """Raised on refusal/content_filter — do not auto-retry further."""


def split_block_batch(blocks: Sequence[SourceBlock]) -> tuple[list[SourceBlock], list[SourceBlock]]:
    """Split on natural midpoints while keeping heading/table context with body."""

    if len(blocks) < 2:
        raise ValueError("cannot split a single-block batch")
    mid = len(blocks) // 2
    # Prefer splitting after a heading so heading stays with following body.
    for index in range(mid, 0, -1):
        block = blocks[index - 1]
        if block.block_type.value in {
            "heading",
            "table_caption",
            "figure_caption",
            "example",
            "comparative_example",
            "preparation_example",
        }:
            mid = index
            break
    left = list(blocks[:mid])
    right = list(blocks[mid:])
    if not left or not right:
        mid = max(1, len(blocks) // 2)
        left = list(blocks[:mid])
        right = list(blocks[mid:])
    return left, right


def merge_section_maps(
    document_id: str,
    parts: Sequence[SectionMapResponse],
    expected_blocks: Sequence[SourceBlock],
) -> SectionMapResponse:
    """Deterministically merge split maps; reject unknown/duplicate-different payloads."""

    expected_ids = [block.block_id for block in expected_blocks]
    expected_set = set(expected_ids)
    seen: dict[str, str] = {}
    merged: list[SectionMapEntry] = []
    for part in parts:
        for section in part.sections:
            payload_key = "|".join(
                [
                    section.role.value if hasattr(section.role, "value") else str(section.role),
                    ",".join(section.source_block_ids),
                    ",".join(section.evidence_ids),
                ]
            )
            for block_id in section.source_block_ids:
                if block_id not in expected_set:
                    raise ValueError(f"unknown block_id in merged section map: {block_id}")
                previous = seen.get(block_id)
                if previous is None:
                    seen[block_id] = payload_key
                elif previous != payload_key:
                    raise ValueError(
                        f"duplicate block_id with different payload: {block_id}"
                    )
            merged.append(section)
    missing = [block_id for block_id in expected_ids if block_id not in seen]
    if missing:
        raise ValueError(f"merged section map missing block_ids: {missing[:20]}")
    # Drop exact-overlap duplicate sections (same block set + role).
    unique: list[SectionMapEntry] = []
    unique_keys: set[str] = set()
    for section in merged:
        key = "|".join(
            [
                section.role.value if hasattr(section.role, "value") else str(section.role),
                ",".join(section.source_block_ids),
            ]
        )
        if key in unique_keys:
            continue
        unique_keys.add(key)
        unique.append(
            section.model_copy(
                update={
                    "section_id": (
                        "SEC-"
                        + hashlib.sha256("|".join(section.source_block_ids).encode())
                        .hexdigest()[:16]
                        .upper()
                    )
                }
            )
        )
    return SectionMapResponse(document_id=document_id, sections=unique)


def deterministic_ambiguous_section_map(
    document_id: str,
    blocks: Sequence[SourceBlock],
) -> SectionMapResponse:
    """Last-resort per-block map when recovery depth is exhausted (no extra LLM call)."""

    sections: list[SectionMapEntry] = []
    for block in blocks:
        sections.append(
            SectionMapEntry(
                section_id=(
                    "SEC-DET-"
                    + hashlib.sha256(block.block_id.encode("utf-8")).hexdigest()[:16].upper()
                ),
                role=SectionRole.AMBIGUOUS,
                title=None,
                source_block_ids=[block.block_id],
                evidence_ids=[evidence_id_for_source(block.block_id)],
                confidence=0.2,
                reason="deterministic_fallback_after_section_map_recovery_exhausted",
            )
        )
    return SectionMapResponse(document_id=document_id, sections=sections)


def recovery_metadata_for_class(
    klass: EmptyCompletionClass,
    *,
    base_max_output: int,
    model_context_window: int,
) -> dict[str, Any]:
    if klass == EmptyCompletionClass.OUTPUT_EXHAUSTED:
        return {
            "recovery_branch": "output_reserve_or_medium_thinking",
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": min(
                max(base_max_output * 2, 24576),
                max(4096, model_context_window // 2),
            ),
            "empty_response_retry": True,
        }
    if klass in {
        EmptyCompletionClass.PROVIDER_EMPTY_STOP,
        EmptyCompletionClass.TRANSPORT_OR_TIMEOUT,
    }:
        return {
            "recovery_branch": "empty_response_retry",
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": min(
                max(base_max_output, 16384),
                max(4096, model_context_window // 2),
            ),
            "empty_response_retry": True,
        }
    if klass == EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER:
        return {"recovery_branch": "provider_blocked"}
    return {"recovery_branch": "malformed_fail_closed"}


def run_section_map_batch_with_recovery(
    *,
    document_id: str,
    blocks: list[SourceBlock],
    artifact: ParsedDocumentArtifact,
    execute: Callable[..., RoutedExecutionResult[Any]],
    parse: Callable[[RoutedExecutionResult[Any]], SectionMapResponse],
    validate_partial: Callable[
        [SectionMapResponse, list[SourceBlock], ParsedDocumentArtifact], set[str]
    ],
    build_context: Callable[[list[SourceBlock], dict[str, Any]], TaskContext],
    build_payload: Callable[[list[SourceBlock], dict[str, Any]], dict[str, Any]],
    base_max_output: int = 16384,
    model_context_window: int = 65536,
    audit: list[dict[str, Any]] | None = None,
    split_depth: int = 0,
) -> SectionMapResponse:
    """Attempt original → class-specific retry → split/merge. No mock fallback."""

    trail = audit if audit is not None else []
    # True when model returned JSON that failed coverage/dup checks (not empty completion).
    structure_failure = False

    def _once(batch: list[SourceBlock], metadata: dict[str, Any], label: str) -> SectionMapResponse:
        if metadata.get("empty_response_retry"):
            time.sleep(_EMPTY_RETRY_BACKOFF_SECONDS)
        context = build_context(batch, metadata)
        payload = build_payload(batch, metadata)
        result = execute(context=context, user_payload=payload)
        trail.append(
            {
                "attempt": label,
                "block_count": len(batch),
                "recovery_branch": metadata.get("recovery_branch", "normal"),
                "cache_hit": bool(result.cache_hit),
                "provider_calls": 0 if result.cache_hit else 1,
                "input_token_estimate": estimate_tokens(
                    "\n\n".join(f"{block.block_id}\n{block.raw_text}" for block in batch)
                ),
            }
        )
        partial = parse(result)
        missing = validate_partial(partial, batch, artifact)
        if missing:
            sample = sorted(missing)[:12]
            raise ValueError(f"section-map incomplete after {label}: missing={sample}")
        return partial

    # Nested split recovery should not repeat Pro/high; start at medium.
    initial_meta: dict[str, Any]
    initial_label: str
    if split_depth > 0:
        initial_meta = {
            "recovery_branch": "output_reserve_or_medium_thinking",
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": min(
                max(base_max_output * 2, 24576),
                max(4096, model_context_window // 2),
            ),
            "empty_response_retry": True,
        }
        initial_label = f"attempt1_medium_d{split_depth}"
    else:
        initial_meta = {"recovery_branch": "normal"}
        initial_label = "attempt1_original"

    try:
        return _once(blocks, initial_meta, initial_label)
    except EmptyCompletionError as first:
        klass = first.meta.empty_completion_class
        trail.append(
            {
                "attempt": "attempt1_failed",
                "empty_completion_class": klass.value,
                "finish_reason": first.meta.finish_reason,
                "reasoning_content_length": first.meta.reasoning_content_length,
                "content_length": first.meta.content_length,
                "provider_prompt_tokens": first.meta.provider_prompt_tokens,
                "provider_completion_tokens": first.meta.provider_completion_tokens,
            }
        )
        if klass == EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER:
            raise ProviderBlockedError(
                f"section-map provider_blocked: {klass.value}"
            ) from first
        if klass == EmptyCompletionClass.INTERRUPTED_LOCAL_RUN:
            raise SectionMapRecoveryExhausted(
                "interrupted_local_run; refuse success resume"
            ) from first
        if klass == EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE and (
            first.meta.finish_reason is None and first.meta.http_status is None
        ):
            raise SectionMapRecoveryExhausted(
                "malformed_provider_response without recoverable signal"
            ) from first

        retry_meta = recovery_metadata_for_class(
            klass,
            base_max_output=base_max_output,
            model_context_window=model_context_window,
        )
        if retry_meta.get("recovery_branch") == "provider_blocked":
            raise ProviderBlockedError("section-map provider_blocked") from first
        if retry_meta.get("recovery_branch") == "malformed_fail_closed":
            raise SectionMapRecoveryExhausted(
                f"section-map fail-closed: {klass.value}"
            ) from first
        try:
            return _once(blocks, retry_meta, "attempt2_recovery")
        except EmptyCompletionError as second:
            trail.append(
                {
                    "attempt": "attempt2_failed",
                    "empty_completion_class": second.meta.empty_completion_class.value,
                    "finish_reason": second.meta.finish_reason,
                }
            )
            if second.meta.empty_completion_class == (
                EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER
            ):
                raise ProviderBlockedError(
                    "section-map provider_blocked after recovery"
                ) from second
        except ValueError:
            structure_failure = True
            trail.append({"attempt": "attempt2_incomplete", "recovery_branch": "split_repair"})
    except ValueError:
        # Non-empty incomplete/duplicate original — still allow bounded split repair.
        structure_failure = True
        trail.append({"attempt": "attempt1_incomplete", "recovery_branch": "split_repair"})

    def _structure_fallback(label: str) -> SectionMapResponse:
        fallback = deterministic_ambiguous_section_map(document_id, blocks)
        trail.append(
            {
                "attempt": label,
                "block_count": len(blocks),
                "recovery_branch": "deterministic_ambiguous_fallback",
                "split_depth": split_depth,
            }
        )
        return fallback

    if len(blocks) < 2:
        if structure_failure:
            return _structure_fallback("attempt_deterministic_single_block")
        raise SectionMapRecoveryExhausted(
            "section-map recovery exhausted; cannot split single-block batch"
        )

    # Attempt 3: split / merge (bounded recursive depth for large theses).
    if split_depth >= MAX_SECTION_MAP_SPLIT_DEPTH:
        if structure_failure:
            return _structure_fallback("attempt_deterministic_depth_cap")
        raise SectionMapRecoveryExhausted(
            "section-map recovery exhausted; split depth limit reached"
        )
    left, right = split_block_batch(blocks)
    split_meta = {
        "recovery_branch": "split_repair",
        "explicit_reasoning_effort": "medium",
        "max_output_tokens_override": min(
            max(base_max_output, 16384),
            max(4096, model_context_window // 2),
        ),
    }
    try:
        left_map = _once(left, split_meta, f"attempt3_split_left_d{split_depth}")
        right_map = _once(right, split_meta, f"attempt3_split_right_d{split_depth}")
    except (EmptyCompletionError, ValueError) as third:
        detail = (
            third.meta.empty_completion_class.value
            if isinstance(third, EmptyCompletionError)
            else str(third)
        )
        trail.append(
            {
                "attempt": "attempt3_failed",
                "detail": detail,
                "split_depth": split_depth,
                "recovery_branch": "recursive_split",
            }
        )
        # One more bounded recursion level per half instead of fail-closed immediately.
        left_map = run_section_map_batch_with_recovery(
            document_id=document_id,
            blocks=left,
            artifact=artifact,
            execute=execute,
            parse=parse,
            validate_partial=validate_partial,
            build_context=build_context,
            build_payload=build_payload,
            base_max_output=base_max_output,
            model_context_window=model_context_window,
            audit=trail,
            split_depth=split_depth + 1,
        )
        right_map = run_section_map_batch_with_recovery(
            document_id=document_id,
            blocks=right,
            artifact=artifact,
            execute=execute,
            parse=parse,
            validate_partial=validate_partial,
            build_context=build_context,
            build_payload=build_payload,
            base_max_output=base_max_output,
            model_context_window=model_context_window,
            audit=trail,
            split_depth=split_depth + 1,
        )
    merged = merge_section_maps(document_id, [left_map, right_map], blocks)
    trail.append(
        {
            "attempt": "attempt3_merged",
            "left_blocks": len(left),
            "right_blocks": len(right),
            "merged_sections": len(merged.sections),
            "recovery_branch": "split_repair",
            "split_depth": split_depth,
        }
    )
    return merged
