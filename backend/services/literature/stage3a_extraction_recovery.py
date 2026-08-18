"""Bounded empty/output-exhausted recovery for Stage 3A extraction batches."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from typing import Any

from backend.domain.literature_stage3a import (
    SampleFormulationExtractionResponse,
)
from backend.domain.literature_v2 import CandidateContextPack
from backend.llm.empty_completion import EmptyCompletionClass, EmptyCompletionError
from backend.llm.routing.models import RoutedExecutionResult, TaskContext

STAGE3A_EXTRACTION_RECOVERY_VERSION = "stage3a-empty-output-recovery-v1"
_EXAMPLE_BOUNDARY = re.compile(
    r"(实施例\s*\d+|对比例\s*\d+|制备例\s*\d+|Example\s*\d+|Comparative\s*Example\s*\d+)",
    re.IGNORECASE,
)
_RELATION = re.compile(
    r"(其余同|同实施例|参照实施例|with the same|same as example)",
    re.I,
)
MAX_MEDIUM_RETRIES = 1
MAX_SEMANTIC_SPLITS = 1
MAX_COMPLETENESS_REPAIRS = 1


class Stage3ARecoveryExhausted(RuntimeError):
    """Raised when medium retry + one semantic split cannot recover."""


class Stage3AProviderBlocked(RuntimeError):
    """Refusal/content_filter — stop document."""


def estimate_candidate_json_tokens(
    *,
    sample_count: int,
    formulation_rows: int,
    evidence_per_candidate: int = 3,
    schema_overhead: int = 800,
) -> int:
    per_sample = 120 + evidence_per_candidate * 40
    per_row = 90 + evidence_per_candidate * 35
    return schema_overhead + sample_count * per_sample + formulation_rows * per_row


def estimate_pack_output_pressure(
    packs: Sequence[CandidateContextPack],
    artifacts: dict[str, Any],
) -> dict[str, int]:
    chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
    table_by_id = {
        row.get("table_id"): row for row in artifacts.get("table_semantics") or []
    }
    sample_hints = 0
    formulation_rows = 0
    for pack in packs:
        for chunk_id in pack.chunk_ids:
            text = str((chunk_by_id.get(chunk_id) or {}).get("text") or "")
            sample_hints += len(_EXAMPLE_BOUNDARY.findall(text))
        for table_id in pack.table_context_ids:
            table = table_by_id.get(table_id) or {}
            cells = table.get("physical_cells") or []
            if cells:
                rows = {int(cell.get("row_index") or 0) for cell in cells}
                formulation_rows += max(1, len(rows))
            else:
                formulation_rows += max(1, len(table.get("material_row_cell_ids") or []) or 1)
    sample_count = max(sample_hints, len(packs))
    json_tokens = estimate_candidate_json_tokens(
        sample_count=sample_count,
        formulation_rows=max(formulation_rows, sample_count),
    )
    return {
        "sample_count": sample_count,
        "formulation_rows": formulation_rows,
        "estimated_json_tokens": json_tokens,
    }


def recovery_metadata_for_output_exhausted(
    *,
    base_max_output: int,
    model_context_window: int,
    estimated_json_tokens: int,
) -> dict[str, Any] | None:
    """Medium retry metadata, or None if final JSON cannot fit ~50% output budget."""

    json_budget = max(2048, base_max_output // 2)
    if estimated_json_tokens > json_budget:
        return None
    return {
        "recovery_branch": "output_exhausted_medium_retry",
        "explicit_reasoning_effort": "medium",
        "max_output_tokens_override": min(
            max(base_max_output, estimated_json_tokens * 2 + 4096),
            max(8192, model_context_window // 2),
        ),
        "empty_response_retry": True,
        "trim_redundant_context": True,
    }


def _sub_pack(
    pack: CandidateContextPack,
    chunk_ids: list[str],
    artifacts: dict[str, Any],
    *,
    suffix: str,
    table_context_ids: list[str] | None = None,
    evidence_ids: list[str] | None = None,
) -> CandidateContextPack:
    chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
    evidence: list[str] = list(evidence_ids or [])
    if not evidence:
        for cid in chunk_ids:
            evidence.extend((chunk_by_id.get(cid) or {}).get("evidence_ids") or [])
    digest = (
        hashlib.sha256(f"{pack.context_pack_id}|{suffix}|{','.join(chunk_ids)}".encode())
        .hexdigest()[:12]
        .upper()
    )
    tables = (
        list(table_context_ids)
        if table_context_ids is not None
        else list(pack.table_context_ids)
    )
    return pack.model_copy(
        update={
            "context_pack_id": f"{pack.context_pack_id}-SUB-{digest}",
            "chunk_ids": chunk_ids,
            "evidence_ids": evidence or list(pack.evidence_ids),
            # Preserve original table IDs so caption/header evidence IDs stay canonical.
            "table_context_ids": tables,
            "token_estimate": max(
                1,
                sum(
                    max(50, len(str((chunk_by_id.get(cid) or {}).get("text") or "")) // 4)
                    for cid in chunk_ids
                ),
            ),
        }
    )


def _split_table_rows(
    pack: CandidateContextPack,
    artifacts: dict[str, Any],
) -> tuple[list[CandidateContextPack], list[CandidateContextPack], str] | None:
    """Split by table data rows while repeating caption/header evidence IDs."""

    if not pack.table_context_ids:
        return None
    table_by_id = {
        row.get("table_id"): row for row in artifacts.get("table_semantics") or []
    }
    chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
    table_id = pack.table_context_ids[0]
    table = table_by_id.get(table_id) or {}
    cells = list(table.get("physical_cells") or [])
    if len(cells) < 4:
        return None
    header_ids = set(table.get("header_cell_ids") or [])
    caption_evidence = [
        eid
        for eid in (table.get("evidence_ids") or [])
        if "caption" in str(eid).lower() or eid in header_ids
    ]
    # Prefer explicit header evidence; fall back to header_cell evidence ids.
    header_evidence = [
        str(cell.get("evidence_id"))
        for cell in cells
        if cell.get("source_cell_id") in header_ids or cell.get("evidence_id") in header_ids
    ]
    shared_evidence = list(
        dict.fromkeys([*caption_evidence, *header_evidence, *(table.get("evidence_ids") or [])])
    )
    row_groups: dict[int, list[dict[str, Any]]] = {}
    for cell in cells:
        if cell.get("source_cell_id") in header_ids:
            continue
        row_groups.setdefault(int(cell.get("row_index") or 0), []).append(cell)
    data_rows = sorted(row_groups)
    if len(data_rows) < 2:
        return None
    mid = len(data_rows) // 2
    left_rows, right_rows = data_rows[:mid], data_rows[mid:]
    # Keep all pack chunks (titles/relation) in both halves; do not fabricate anchors.
    chunk_ids = list(pack.chunk_ids)
    left_evidence = list(
        dict.fromkeys(
            [
                *shared_evidence,
                *[
                    str(cell.get("evidence_id"))
                    for row in left_rows
                    for cell in row_groups[row]
                    if cell.get("evidence_id")
                ],
            ]
        )
    )
    right_evidence = list(
        dict.fromkeys(
            [
                *shared_evidence,
                *[
                    str(cell.get("evidence_id"))
                    for row in right_rows
                    for cell in row_groups[row]
                    if cell.get("evidence_id")
                ],
            ]
        )
    )
    # Drop unused chunk text only when chunk has no overlapping evidence and is pure duplicate.
    def _keep_chunks(eids: list[str]) -> list[str]:
        kept = []
        for cid in chunk_ids:
            chunk = chunk_by_id.get(cid) or {}
            chunk_eids = set(chunk.get("evidence_ids") or [])
            text = str(chunk.get("text") or "")
            if chunk_eids & set(eids) or _EXAMPLE_BOUNDARY.search(text) or _RELATION.search(text):
                kept.append(cid)
        return kept or chunk_ids

    left = [
        _sub_pack(
            pack,
            _keep_chunks(left_evidence),
            artifacts,
            suffix="TROW-L",
            table_context_ids=[table_id],
            evidence_ids=left_evidence,
        )
    ]
    right = [
        _sub_pack(
            pack,
            _keep_chunks(right_evidence),
            artifacts,
            suffix="TROW-R",
            table_context_ids=[table_id],
            evidence_ids=right_evidence,
        )
    ]
    return left, right, "table_data_row_boundary"


def split_packs_semantically(
    packs: Sequence[CandidateContextPack],
    artifacts: dict[str, Any],
) -> tuple[list[CandidateContextPack], list[CandidateContextPack], str]:
    """Split on example/table boundaries; never blind fixed-token cuts."""

    if len(packs) >= 2:
        mid = len(packs) // 2
        chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
        for index in range(mid, 0, -1):
            pack = packs[index - 1]
            texts = [
                str((chunk_by_id.get(cid) or {}).get("text") or "")
                for cid in pack.chunk_ids
            ]
            if any(_EXAMPLE_BOUNDARY.search(text) for text in texts) or pack.table_context_ids:
                mid = index
                break
        left, right = list(packs[:mid]), list(packs[mid:])
        if left and right:
            return left, right, "pack_example_or_table_boundary"

    pack = packs[0]
    table_split = _split_table_rows(pack, artifacts)
    if table_split is not None:
        return table_split

    if len(pack.chunk_ids) < 2:
        raise Stage3ARecoveryExhausted("cannot semantically split a single-chunk pack")
    chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
    boundaries = [0]
    for index, chunk_id in enumerate(pack.chunk_ids):
        if index == 0:
            continue
        text = str((chunk_by_id.get(chunk_id) or {}).get("text") or "")
        if _EXAMPLE_BOUNDARY.search(text):
            boundaries.append(index)
    boundaries.append(len(pack.chunk_ids))
    if len(boundaries) >= 3:
        cut = boundaries[1]
        left_ids = list(pack.chunk_ids[:cut])
        right_ids = list(pack.chunk_ids[cut:])
        reason = "chunk_example_boundary"
    else:
        mid = len(pack.chunk_ids) // 2
        left_ids = list(pack.chunk_ids[:mid])
        right_ids = list(pack.chunk_ids[mid:])
        reason = "chunk_midpoint_with_table_context"
    if not left_ids or not right_ids:
        raise Stage3ARecoveryExhausted("semantic split produced an empty half")
    # Dependent examples that only say “其余同实施例X” keep relation + base context.
    right_text = " ".join(
        str((chunk_by_id.get(cid) or {}).get("text") or "") for cid in right_ids[:1]
    )
    if _RELATION.search(right_text) and left_ids:
        right_ids = [left_ids[-1], *right_ids]
    left = [_sub_pack(pack, left_ids, artifacts, suffix="L")]
    right = [_sub_pack(pack, right_ids, artifacts, suffix="R")]
    return left, right, reason


def merge_sample_formulation_responses(
    parts: Sequence[SampleFormulationExtractionResponse],
    *,
    conflicts: list[dict[str, Any]] | None = None,
) -> SampleFormulationExtractionResponse:
    """Deterministic merge; reject same local_ref with different payload."""

    samples: list[Any] = []
    facts: list[Any] = []
    seen_sample: dict[str, str] = {}
    seen_fact: dict[str, str] = {}
    trail = conflicts if conflicts is not None else []
    for part in parts:
        for sample in part.samples:
            key = sample.local_ref
            payload = json.dumps(sample.model_dump(mode="json"), sort_keys=True)
            previous = seen_sample.get(key)
            if previous is None:
                seen_sample[key] = payload
                samples.append(sample)
            elif previous != payload:
                trail.append(
                    {
                        "type": "sample_payload_conflict",
                        "local_ref": key,
                        "resolution": "reject_same_id_different_payload",
                    }
                )
                raise ValueError(f"duplicate sample local_ref with different payload: {key}")
        for fact in part.formulation_facts:
            key = "|".join(
                [
                    fact.local_sample_ref,
                    fact.canonical_field_code or fact.unmapped_concept or "",
                    ",".join(fact.cell_evidence_ids or fact.evidence_ids),
                ]
            )
            payload = json.dumps(fact.model_dump(mode="json"), sort_keys=True)
            previous = seen_fact.get(key)
            if previous is None:
                seen_fact[key] = payload
                facts.append(fact)
            elif previous != payload:
                trail.append(
                    {
                        "type": "formulation_payload_conflict",
                        "key": key,
                        "resolution": "reject_same_id_different_payload",
                    }
                )
                raise ValueError(f"duplicate formulation fact with different payload: {key}")
            # Identical payload → deterministic dedupe (overlap).
    return SampleFormulationExtractionResponse(samples=samples, formulation_facts=facts)


def audit_pack_completeness(
    *,
    original_packs: Sequence[CandidateContextPack],
    artifacts: dict[str, Any],
    response: SampleFormulationExtractionResponse,
) -> dict[str, Any]:
    """Bounded completeness audit: every example/row/evidence gets a disposition."""

    chunk_by_id = {row["chunk_id"]: row for row in artifacts.get("chunks") or []}
    table_by_id = {
        row.get("table_id"): row for row in artifacts.get("table_semantics") or []
    }
    example_ids: list[str] = []
    for pack in original_packs:
        for chunk_id in pack.chunk_ids:
            text = str((chunk_by_id.get(chunk_id) or {}).get("text") or "")
            for match in _EXAMPLE_BOUNDARY.finditer(text):
                example_ids.append(match.group(0))
    extracted_sample_text = " ".join(
        f"{s.sample_code_raw or ''} {s.local_ref}" for s in response.samples
    )
    dispositions: list[dict[str, str]] = []
    for example in example_ids:
        status = "extracted" if example.replace(" ", "") in extracted_sample_text.replace(
            " ", ""
        ) else "unresolved"
        dispositions.append({"unit": "example", "id": example, "disposition": status})

    for pack in original_packs:
        for table_id in pack.table_context_ids:
            table = table_by_id.get(table_id) or {}
            cells = table.get("physical_cells") or []
            header_ids = set(table.get("header_cell_ids") or [])
            rows = sorted(
                {
                    int(cell.get("row_index") or 0)
                    for cell in cells
                    if cell.get("source_cell_id") not in header_ids
                }
            )
            used_cells = {
                eid
                for fact in response.formulation_facts
                for eid in (fact.cell_evidence_ids or fact.evidence_ids)
            }
            for row in rows:
                row_eids = {
                    str(cell.get("evidence_id"))
                    for cell in cells
                    if int(cell.get("row_index") or 0) == row and cell.get("evidence_id")
                }
                if row_eids & used_cells:
                    status = "extracted"
                elif not row_eids:
                    status = "unrelated"
                else:
                    status = "unresolved"
                dispositions.append(
                    {
                        "unit": "table_row",
                        "id": f"{table_id}:r{row}",
                        "disposition": status,
                    }
                )
            for eid in pack.evidence_ids:
                if any(d["id"] == eid for d in dispositions):
                    continue
                if eid in used_cells or any(
                    eid in (s.evidence_ids or []) for s in response.samples
                ):
                    status = "extracted"
                else:
                    status = "unresolved"
                dispositions.append(
                    {"unit": "evidence", "id": eid, "disposition": status}
                )
    return {
        "audit_version": "stage3a-completeness-audit-v1",
        "disposition_count": len(dispositions),
        "unresolved_count": sum(1 for d in dispositions if d["disposition"] == "unresolved"),
        "dispositions": dispositions,
    }


def trim_redundant_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Drop only redundant overlap/quotes; keep identity/relation/table headers."""

    trimmed: dict[str, Any] = json.loads(json.dumps(payload))
    for pack in trimmed.get("packs") or []:
        seen_quotes: set[str] = set()
        chunks = []
        for chunk in pack.get("chunks") or []:
            text = str(chunk.get("text") or "")
            fingerprint = hashlib.sha256(text.encode()).hexdigest()
            if fingerprint in seen_quotes and not _RELATION.search(text):
                continue
            seen_quotes.add(fingerprint)
            chunks.append(chunk)
        pack["chunks"] = chunks
    return trimmed


def run_sample_formulation_with_recovery(
    *,
    packs: list[CandidateContextPack],
    artifacts: dict[str, Any],
    execute: Callable[..., RoutedExecutionResult[Any]],
    parse: Callable[[RoutedExecutionResult[Any]], SampleFormulationExtractionResponse],
    build_context: Callable[[list[CandidateContextPack], dict[str, Any]], TaskContext],
    build_payload: Callable[[list[CandidateContextPack], dict[str, Any]], dict[str, Any]],
    base_max_output: int,
    model_context_window: int,
    prior_thinking_level: str | None = "high",
    already_failed_high: bool | None = None,
    audit: list[dict[str, Any]] | None = None,
) -> SampleFormulationExtractionResponse:
    """Attempt2 medium → Attempt3 semantic split. Never repeats identical Pro/high."""

    trail = audit if audit is not None else []
    pressure = estimate_pack_output_pressure(packs, artifacts)
    medium_retries = 0
    semantic_splits = 0
    if already_failed_high is None:
        already_failed_high = prior_thinking_level in {None, "high", "max"}

    def _once(
        batch: list[CandidateContextPack],
        metadata: dict[str, Any],
        label: str,
    ) -> SampleFormulationExtractionResponse:
        payload = build_payload(batch, metadata)
        if metadata.get("trim_redundant_context"):
            payload = trim_redundant_payload(payload)
        context = build_context(batch, metadata)
        result = execute(context=context, user_payload=payload, packs=batch)
        batch_pressure = estimate_pack_output_pressure(batch, artifacts)
        trail.append(
            {
                "attempt": label,
                "recovery_branch": metadata.get("recovery_branch", "normal"),
                "pack_ids": [pack.context_pack_id for pack in batch],
                "cache_hit": bool(result.cache_hit),
                "estimated_json_tokens": batch_pressure["estimated_json_tokens"],
                "sample_count": batch_pressure["sample_count"],
                "formulation_rows": batch_pressure["formulation_rows"],
            }
        )
        return parse(result)

    # Attempt 1 (Pro/high) already failed — skip identical config.
    if already_failed_high:
        trail.append(
            {
                "attempt": "attempt1_skipped_prior_high",
                "recovery_branch": "skip_identical_pro_high",
                "empty_completion_class": EmptyCompletionClass.OUTPUT_EXHAUSTED.value,
                "prior_thinking_level": prior_thinking_level,
            }
        )
    else:
        trail.append(
            {
                "attempt": "attempt1_was_already_medium",
                "recovery_branch": "skip_identical_pro_medium",
                "prior_thinking_level": prior_thinking_level,
            }
        )

    if already_failed_high and medium_retries < MAX_MEDIUM_RETRIES:
        retry_meta = recovery_metadata_for_output_exhausted(
            base_max_output=base_max_output,
            model_context_window=model_context_window,
            estimated_json_tokens=int(pressure["estimated_json_tokens"]),
        )
        if retry_meta is not None:
            medium_retries += 1
            try:
                response = _once(packs, retry_meta, "attempt2_medium")
                audit_result = audit_pack_completeness(
                    original_packs=packs,
                    artifacts=artifacts,
                    response=response,
                )
                trail.append({"attempt": "completeness_audit", **audit_result})
                return response
            except EmptyCompletionError as exc:
                trail.append(
                    {
                        "attempt": "attempt2_failed",
                        "empty_completion_class": exc.meta.empty_completion_class.value,
                        "finish_reason": exc.meta.finish_reason,
                        "reasoning_content_length": exc.meta.reasoning_content_length,
                    }
                )
                if exc.meta.empty_completion_class == (
                    EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER
                ):
                    raise Stage3AProviderBlocked("stage3a provider_blocked") from exc
            except (ValueError, json.JSONDecodeError) as exc:
                trail.append(
                    {"attempt": "attempt2_json_failed", "error": type(exc).__name__}
                )
        else:
            trail.append(
                {
                    "attempt": "attempt2_skipped_json_too_large",
                    "estimated_json_tokens": pressure["estimated_json_tokens"],
                    "json_budget": max(2048, base_max_output // 2),
                }
            )

    if semantic_splits >= MAX_SEMANTIC_SPLITS:
        raise Stage3ARecoveryExhausted("stage3a recovery split budget exhausted")
    left, right, reason = split_packs_semantically(packs, artifacts)
    semantic_splits += 1
    split_meta = {
        "recovery_branch": "semantic_split_repair",
        "explicit_reasoning_effort": "medium",
        "max_output_tokens_override": min(
            max(base_max_output, 16384),
            max(8192, model_context_window // 2),
        ),
        "trim_redundant_context": True,
        "split_reason": reason,
    }
    try:
        left_resp = _once(left, split_meta, "attempt3_split_left")
        right_resp = _once(right, split_meta, "attempt3_split_right")
    except EmptyCompletionError as exc:
        trail.append(
            {
                "attempt": "attempt3_failed",
                "empty_completion_class": exc.meta.empty_completion_class.value,
                "finish_reason": exc.meta.finish_reason,
            }
        )
        raise Stage3ARecoveryExhausted(
            "stage3a recovery exhausted after semantic split"
        ) from exc
    conflicts: list[dict[str, Any]] = []
    merged = merge_sample_formulation_responses(
        [left_resp, right_resp], conflicts=conflicts
    )
    audit_result = audit_pack_completeness(
        original_packs=packs,
        artifacts=artifacts,
        response=merged,
    )
    trail.append(
        {
            "attempt": "attempt3_merged",
            "split_reason": reason,
            "left_packs": [p.context_pack_id for p in left],
            "right_packs": [p.context_pack_id for p in right],
            "samples": len(merged.samples),
            "formulation_facts": len(merged.formulation_facts),
            "conflicts": conflicts,
            "lineage": {
                "parent_pack_ids": [p.context_pack_id for p in packs],
                "sub_pack_ids": [
                    *[p.context_pack_id for p in left],
                    *[p.context_pack_id for p in right],
                ],
                "split_reason": reason,
            },
            "completeness_audit": audit_result,
            "medium_retries": medium_retries,
            "semantic_splits": semantic_splits,
            "max_completeness_repairs": MAX_COMPLETENESS_REPAIRS,
        }
    )
    return merged
