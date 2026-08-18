"""Zero-provider planning for the THS Stage 3A nine-evidence repair wave.

The planner intentionally keeps evidence disposition separate from candidate
creation.  Only ``new_candidate_required`` can lead to a future candidate, and
even then the candidate remains subject to the normal Stage 3A validators.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, ConfigDict, Field

from backend.core.config import Settings
from backend.domain.literature_stage3a import CandidateType
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _messages_hash,
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    build_route_cache_key,
    request_token_contract,
)
from backend.llm.routing.models import (
    RiskLevel,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.task_types import TaskType
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_completeness_v3_execution import (
    _NoCallProvider,
    _sha256_file,
)
from backend.services.literature.stage3a_execution_r1_runner import (
    _execution_settings,
)
from backend.services.literature.stage3a_pipeline import _canonical_json_hash

DOCUMENT_ID = "THS-EF260825E03E"
REPAIR_PROPOSAL_SHA256 = "8aadf095ebe64b3d17716a0dcc8ba7921dd6b2ad939464a1eff158e64633ba91"
IMMUTABLE_SNAPSHOT_SHA256 = "c1cb3c41b11865fa3bf145866023529bfde4445bb8b447f10009a89870a0d7be"
BASELINE_USAGE = {
    "provider_calls": 446,
    "input_tokens": 7_160_905,
    "output_tokens": 1_805_520,
}
CURRENT_APPROVED_CAPS = {
    "provider_calls": 449,
    "input_tokens": 7_400_000,
    "output_tokens": 2_150_000,
}
INPUT_BILLING_FACTOR = 1.35
OUTPUT_BILLING_FACTOR = 1.50
CALL_RESERVE = 0
OUTPUT_JSON_TARGET_LIMIT = 6_000
PROMPT_VERSION = "stage3a-evidence-repair-v1"
SCHEMA_VERSION = "literature-stage3a-evidence-repair-v1"
PLAN_VERSION = "stage3a-completeness-repair-wave-8aad-evidence-v1"
VALIDATOR_VERSION = "stage3a-evidence-repair-validator-v1"
DISPOSITION_POLICY_VERSION = "stage3a-evidence-disposition-v1"

MATRIX_FILENAME = "stage3a_completeness_repair_wave_8aad_evidence_matrix.json"
DETERMINISTIC_FILENAME = "stage3a_completeness_repair_wave_8aad_deterministic_dispositions.jsonl"
PROPOSAL_FILENAME = "stage3a_completeness_repair_wave_8aad_execution_proposal.json"
OUTPUT_FEASIBILITY_FILENAME = "stage3a_completeness_repair_wave_8aad_output_feasibility.json"
STABILITY_FILENAME = "stage3a_completeness_repair_wave_8aad_stability_proof.json"
SOURCE_REPAIR_FILENAME = "stage3a_completeness_audit_v3_repair_wave_8aadf095ebe6.json"

EvidenceDisposition = Literal[
    "supports_existing_candidate",
    "new_candidate_required",
    "context_only",
    "duplicate_or_alias",
    "non_factual_evidence",
    "excluded_secondary",
    "unresolved_for_review",
]


class RepairPayloadField(BaseModel):
    """Bounded generic field emitted only for a proposed repair candidate."""

    model_config = ConfigDict(extra="forbid")

    key: str = Field(min_length=1, max_length=64)
    value: str = Field(max_length=512)


class EvidenceRepairDecision(BaseModel):
    """Evidence-bound LLM repair decision."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1, max_length=64)
    disposition: EvidenceDisposition
    existing_candidate_ids: list[str] = Field(default_factory=list, max_length=16)
    candidate_type: CandidateType | None = None
    canonical_field_code: str | None = Field(default=None, max_length=128)
    sample_id: str | None = Field(default=None, max_length=128)
    test_method_id: str | None = Field(default=None, max_length=128)
    structured_payload: list[RepairPayloadField] = Field(
        default_factory=list,
        max_length=16,
    )
    reason: str = Field(min_length=1, max_length=256)
    confidence: float = Field(ge=0, le=1)


class EvidenceRepairResponse(BaseModel):
    """Strict bounded response for a compact evidence repair request."""

    model_config = ConfigDict(extra="forbid")

    repairs: list[EvidenceRepairDecision] = Field(min_length=1, max_length=9)


class EvidenceRepairPlanningError(ValueError):
    """The zero-call repair planner failed closed."""


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode(
        "utf-8"
    )


def _canonical_jsonl(rows: list[dict[str, Any]]) -> bytes:
    return (
        "".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
            for row in rows
        )
    ).encode("utf-8")


def _write_once_bytes(path: Path, data: bytes) -> bool:
    if path.is_file():
        if path.read_bytes() != data:
            raise EvidenceRepairPlanningError(f"write-once repair artifact changed: {path.name}")
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)
    return True


def _read_json(path: Path) -> dict[str, Any]:
    return cast(dict[str, Any], json.loads(path.read_text(encoding="utf-8")))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _prompt(project_root: Path) -> str:
    return (
        project_root / "backend" / "prompts" / "literature_v2" / "stage3a_evidence_repair_v1.txt"
    ).read_text(encoding="utf-8")


def validate_repair_response(
    response: EvidenceRepairResponse,
    *,
    allowed_evidence_ids: set[str],
    allowed_candidate_ids: set[str],
) -> None:
    """Enforce target scope before any future candidate validation."""

    returned = [row.evidence_id for row in response.repairs]
    if set(returned) != allowed_evidence_ids or len(returned) != len(set(returned)):
        raise EvidenceRepairPlanningError("repair response evidence scope mismatch")
    for row in response.repairs:
        if not set(row.existing_candidate_ids).issubset(allowed_candidate_ids):
            raise EvidenceRepairPlanningError("repair response candidate scope mismatch")
        if row.disposition == "new_candidate_required":
            if row.candidate_type is None or not row.structured_payload:
                raise EvidenceRepairPlanningError(
                    "new candidate decision requires type and structured payload"
                )
        elif any(
            (
                row.candidate_type is not None,
                row.canonical_field_code is not None,
                row.sample_id is not None,
                row.test_method_id is not None,
                bool(row.structured_payload),
            )
        ):
            raise EvidenceRepairPlanningError("non-new disposition cannot propose candidate fields")


def _source_quote_from_span(
    *,
    chunk: dict[str, Any],
    span: dict[str, Any],
) -> str:
    spans = list(chunk.get("source_spans") or [])
    parts = str(chunk.get("text") or "").split("\n\n")
    try:
        ordinal = spans.index(span)
    except ValueError as exc:
        raise EvidenceRepairPlanningError("source span missing from chunk") from exc
    if ordinal >= len(parts):
        raise EvidenceRepairPlanningError("cannot align source span to source text")
    text = parts[ordinal]
    start = int(span.get("character_start") or 0)
    end = int(span.get("character_end") or len(text))
    return text[start:end]


def _all_candidate_evidence_ids(candidate: dict[str, Any]) -> set[str]:
    fields = (
        "evidence_ids",
        "cell_evidence_ids",
        "column_header_evidence_ids",
        "row_header_evidence_ids",
    )
    values: set[str] = set()
    for field in fields:
        values.update(str(item) for item in candidate.get(field) or [])
        values.update(str(item) for item in (candidate.get("raw_payload") or {}).get(field) or [])
    return values


def _source_records(
    *,
    evidence_ids: list[str],
    chunks: list[dict[str, Any]],
    section_map: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for chunk in chunks:
        for cell in chunk.get("table_cells") or []:
            evidence_id = str(cell.get("evidence_id") or "")
            if evidence_id not in evidence_ids:
                continue
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "exact_source_quote": str(cell.get("raw_text") or ""),
                "canonical_locator": cell.get("locator") or {},
                "chunk_id": chunk["chunk_id"],
                "section_roles": chunk.get("section_roles") or [],
                "table_provenance": {
                    "table_id": cell.get("source_table_id"),
                    "cell_id": cell.get("source_cell_id"),
                    "row_index": cell.get("row_index"),
                    "column_index": cell.get("column_index"),
                    "header_path": cell.get("header_path") or [],
                },
            }
        for span in chunk.get("source_spans") or []:
            evidence_id = str(span.get("evidence_id") or "")
            if evidence_id not in evidence_ids:
                continue
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "exact_source_quote": _source_quote_from_span(chunk=chunk, span=span),
                "canonical_locator": {
                    "locator_type": "text_span",
                    "locator_version": "evidence-locator-v1.0",
                    **span,
                },
                "chunk_id": chunk["chunk_id"],
                "section_roles": chunk.get("section_roles") or [],
                "table_provenance": None,
            }
    # Section-map evidence can duplicate a source-block anchor without carrying
    # its own Stage 2 source span. Resolve it only by exact source_block_id.
    chunk_by_block: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for chunk in chunks:
        for span in chunk.get("source_spans") or []:
            chunk_by_block.setdefault(str(span["source_block_id"]), []).append((chunk, span))
    for section in section_map:
        section_evidence = list(section.get("evidence_ids") or [])
        source_blocks = list(section.get("source_block_ids") or [])
        if len(section_evidence) != len(source_blocks):
            continue
        for evidence_id, source_block_id in zip(section_evidence, source_blocks, strict=True):
            if evidence_id not in evidence_ids or evidence_id in records:
                continue
            matches = chunk_by_block.get(str(source_block_id)) or []
            if len(matches) != 1:
                raise EvidenceRepairPlanningError(
                    f"{evidence_id}: section-map source block is not uniquely resolvable"
                )
            chunk, span = matches[0]
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "exact_source_quote": _source_quote_from_span(chunk=chunk, span=span),
                "canonical_locator": {
                    "locator_type": "text_span",
                    "locator_version": "evidence-locator-v1.0",
                    **span,
                },
                "chunk_id": chunk["chunk_id"],
                "section_roles": [section.get("role")],
                "table_provenance": None,
                "locator_recovered_from_section_map_alias": True,
                "source_evidence_id": span["evidence_id"],
            }
    missing = set(evidence_ids) - set(records)
    if missing:
        raise EvidenceRepairPlanningError(
            "missing evidence source records: " + ",".join(sorted(missing))
        )
    return records


def _context_pack_rows(
    evidence_id: str,
    context_packs: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "context_pack_id": row["context_pack_id"],
            "context_scope": row.get("context_scope"),
            "categories": row.get("categories") or [],
            "chunk_ids": row.get("chunk_ids") or [],
            "table_context_ids": row.get("table_context_ids") or [],
        }
        for row in context_packs
        if evidence_id in set(row.get("evidence_ids") or [])
    ]


def _source_category(
    source: dict[str, Any],
    packs: list[dict[str, Any]],
) -> str:
    roles = set(source.get("section_roles") or [])
    if "conclusion_secondary_summary" in roles:
        return "secondary_conclusion_summary"
    if source.get("table_provenance"):
        return "primary_table_measurement"
    if "synthesis_procedure" in roles:
        return "primary_synthesis_heading"
    if any(row.get("context_scope") == "primary" for row in packs):
        return "primary_measurement_context"
    return "review_context"


def _sample_dependency(
    source: dict[str, Any],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    table = source.get("table_provenance") or {}
    header_path = list(table.get("header_path") or [])
    sample_label = next(
        (
            item
            for item in header_path
            if item in {"本配方（PVC、PU）", "本配方（PE）", "市售胶黏剂"}
        ),
        None,
    )
    if sample_label:
        matches = [
            row["candidate_id"]
            for row in candidates
            if row.get("candidate_type") == "sample_mention"
            and (row.get("raw_payload") or {}).get("sample_code_raw") == sample_label
        ]
        return {
            "sample_label": sample_label,
            "sample_candidate_ids": sorted(matches),
            "test_method_candidate_ids": [],
            "dependency_status": (
                "sample_candidates_present_method_unmapped"
                if matches
                else "sample_dependency_missing"
            ),
        }
    quote = str(source.get("exact_source_quote") or "")
    if quote.casefold() == "250 ml".casefold():
        matches = [
            row["candidate_id"]
            for row in candidates
            if row.get("candidate_type") == "sample_mention"
            and "250 ml" in str((row.get("raw_payload") or {}).get("source_quote") or "").casefold()
        ]
        return {
            "sample_label": "250 mL",
            "sample_candidate_ids": sorted(matches),
            "test_method_candidate_ids": [],
            "dependency_status": "distinct_locator_semantic_linkage_ambiguous",
        }
    return {
        "sample_label": None,
        "sample_candidate_ids": [],
        "test_method_candidate_ids": [],
        "dependency_status": "not_applicable",
    }


def _deterministic_policy(
    evidence_id: str,
) -> tuple[EvidenceDisposition | None, str, list[str], str | None]:
    policy: dict[str, tuple[EvidenceDisposition | None, str, list[str], str | None]] = {
        "EVD-10A4E4FB698D95733E93": (
            "new_candidate_required",
            "explicit_primary_table_value_with_sample_column_and_property_row",
            [],
            None,
        ),
        "EVD-658EB79946DFF400AF12": (
            "new_candidate_required",
            "explicit_primary_table_value_with_sample_column_and_property_row",
            [],
            None,
        ),
        "EVD-706B2118BF5F4A5E5814": (
            "excluded_secondary",
            "conclusion_secondary_summary_is_not_a_new_source_fact",
            [],
            None,
        ),
        "EVD-83138FF57FE27BEF8A95": (
            "context_only",
            "section_heading_supplies_procedure_context_only",
            [],
            None,
        ),
        "EVD-8A218DA31F67F3AB5119": (
            "new_candidate_required",
            "explicit_primary_table_value_with_sample_column_and_property_row",
            [],
            None,
        ),
        "EVD-93E0EF8151414EA8FCA1": (
            "duplicate_or_alias",
            "same_source_block_locator_and_exact_quote_as_canonical_anchor",
            [],
            "EVD-AA96A1980BA5D60E4148",
        ),
        "EVD-94B3D0C4CD183E53C9B7": (
            "context_only",
            "table_property_header_is_context_for_value_cells",
            [],
            None,
        ),
        "EVD-9D0668AA5A00B036E824": (
            "context_only",
            "conclusion_section_heading_is_non_factual_context",
            [],
            None,
        ),
        "EVD-AA96A1980BA5D60E4148": (
            None,
            "isolated_scale_label_has_distinct_locator_and_ambiguous_sample_linkage",
            ["CAND-SAMP-C04B14E6646B63F6"],
            None,
        ),
    }
    try:
        return policy[evidence_id]
    except KeyError as exc:
        raise EvidenceRepairPlanningError(f"unapproved repair evidence ID: {evidence_id}") from exc


def _matrix_rows(
    *,
    evidence_ids: list[str],
    sources: dict[str, dict[str, Any]],
    context_packs: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for evidence_id in sorted(evidence_ids):
        source = sources[evidence_id]
        packs = _context_pack_rows(evidence_id, context_packs)
        direct = sorted(
            row["candidate_id"]
            for row in candidates
            if evidence_id in _all_candidate_evidence_ids(row)
        )
        disposition, rule, possible_candidates, alias_of = _deterministic_policy(evidence_id)
        dependency = _sample_dependency(source, candidates)
        semantic_equivalents = (
            possible_candidates if evidence_id == "EVD-AA96A1980BA5D60E4148" else []
        )
        why_missing = (
            "section-map alias was not propagated to the canonical source anchor"
            if alias_of
            else (
                "completeness reconciliation treated an undisposed evidence anchor as "
                "requiring repair without an independent evidence disposition"
            )
        )
        row = {
            **source,
            "source_category": _source_category(source, packs),
            "chunk_context_packs": packs,
            "sample_method_dependency": dependency,
            "existing_candidate_bindings": direct,
            "canonical_evidence_aliases": ([alias_of] if alias_of else []),
            "semantic_equivalent_candidate_ids": semantic_equivalents,
            "semantic_equivalent_candidate_status": (
                "ambiguous_distinct_locator" if semantic_equivalents else "none"
            ),
            "current_missing_disposition_reason": why_missing,
            "python_deterministic": disposition is not None,
            "recommended_disposition": disposition or "unresolved_for_review",
            "deterministic_rule": rule,
            "llm_required": disposition is None,
        }
        if alias_of:
            row["canonical_evidence_representative"] = alias_of
        rows.append(row)
    return rows


def _deterministic_rows(matrix: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in matrix:
        if not row["python_deterministic"]:
            continue
        input_payload = {
            "evidence_id": row["evidence_id"],
            "exact_source_quote": row["exact_source_quote"],
            "canonical_locator": row["canonical_locator"],
            "source_category": row["source_category"],
            "table_provenance": row["table_provenance"],
            "sample_method_dependency": row["sample_method_dependency"],
            "existing_candidate_bindings": row["existing_candidate_bindings"],
            "canonical_evidence_aliases": row["canonical_evidence_aliases"],
        }
        rows.append(
            {
                "evidence_id": row["evidence_id"],
                "disposition": row["recommended_disposition"],
                "rule": row["deterministic_rule"],
                "input_sha256": _canonical_json_hash(input_payload),
                "target_candidate_ids": (
                    row["semantic_equivalent_candidate_ids"]
                    if row["recommended_disposition"] == "supports_existing_candidate"
                    else []
                ),
                "canonical_evidence_representative": row.get("canonical_evidence_representative"),
                "candidate_creation_authorized": (
                    row["recommended_disposition"] == "new_candidate_required"
                ),
                "provider_calls": 0,
            }
        )
    return rows


def _llm_payload(
    *,
    matrix: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    provider_rows = [row for row in matrix if row["llm_required"]]
    candidate_ids = sorted(
        {
            candidate_id
            for row in provider_rows
            for candidate_id in row["semantic_equivalent_candidate_ids"]
        }
    )
    candidate_projection = [
        {
            "candidate_id": row["candidate_id"],
            "candidate_type": row["candidate_type"],
            "validation_status": row["validation_status"],
            "disposition": row.get("disposition"),
            "evidence_ids": row.get("evidence_ids") or [],
            "context_pack_id": row.get("context_pack_id"),
            "raw_payload": row.get("raw_payload") or {},
        }
        for row in candidates
        if row["candidate_id"] in set(candidate_ids)
    ]
    return {
        "document_id": DOCUMENT_ID,
        "repair_wave": REPAIR_PROPOSAL_SHA256,
        "provider_required_evidence_ids": [row["evidence_id"] for row in provider_rows],
        "evidence": [
            {
                key: row[key]
                for key in (
                    "evidence_id",
                    "exact_source_quote",
                    "canonical_locator",
                    "source_category",
                    "chunk_id",
                    "table_provenance",
                    "chunk_context_packs",
                    "sample_method_dependency",
                    "canonical_evidence_aliases",
                    "semantic_equivalent_candidate_ids",
                )
            }
            for row in provider_rows
        ],
        "existing_candidates": candidate_projection,
        "allowed_candidate_ids": candidate_ids,
        "allowed_candidate_types": [item.value for item in CandidateType],
        "allowed_dispositions": [
            "supports_existing_candidate",
            "new_candidate_required",
            "context_only",
            "duplicate_or_alias",
            "non_factual_evidence",
            "excluded_secondary",
            "unresolved_for_review",
        ],
        "field_and_unit_contract": {
            "new_field_codes_forbidden": True,
            "new_units_forbidden": True,
            "python_revalidation_required": True,
        },
    }


def _request_contract(
    *,
    settings: Settings,
    stage3a_dir: Path,
    payload: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    routed_settings = _execution_settings(settings, stage3a_dir=stage3a_dir)
    executor = create_routed_executor(routed_settings, provider=_NoCallProvider())
    context, messages = build_repair_execution_inputs(
        settings=routed_settings,
        payload=payload,
    )
    decision = executor.router.route(context)
    if decision.model_tier.value != "pro":
        raise EvidenceRepairPlanningError("repair route must resolve to DeepSeek Pro")
    decision = decision.model_copy(
        update={
            "thinking_mode": ThinkingMode.DISABLED,
            "reasoning_effort": None,
            "max_retries": 0,
            "route_override": True,
            "override_reason": "evidence_repair_compact_json_no_thinking",
        }
    )
    structured = _with_response_schema(messages, EvidenceRepairResponse)
    request = build_provider_request(decision, structured)
    tokens = request_token_contract(decision, request)
    cache_key = build_route_cache_key(
        task_type=context.task_type,
        document_id=context.document_id,
        input_content_hash=_messages_hash(messages),
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
        routing_policy_version=decision.routing_policy_version,
        model_name=str(decision.model_name),
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
    )
    contract = {
        **tokens,
        "canonical_request_sha256": _payload_hash(request),
        "cache_key": cache_key,
        "provider": "deepseek",
        "model_name": decision.model_name,
        "model_tier": decision.model_tier.value,
        "thinking_mode": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_retries": decision.max_retries,
        "prompt_version": PROMPT_VERSION,
        "prompt_sha256": hashlib.sha256(_prompt(settings.project_root).encode("utf-8")).hexdigest(),
        "schema_version": SCHEMA_VERSION,
        "schema_sha256": _canonical_json_hash(EvidenceRepairResponse.model_json_schema()),
        "routing_policy_version": decision.routing_policy_version,
        "validator_version": VALIDATOR_VERSION,
        "normalization_policy": "nonsemantic-note-overflow-policy-v1",
        "raw_response_capture_policy": "provider-raw-response-capture-v1",
        "transport_retry_included": False,
    }
    return contract, request


def build_repair_execution_inputs(
    *,
    settings: Settings,
    payload: dict[str, Any],
) -> tuple[TaskContext, list[dict[str, str]]]:
    """Return the exact task context and messages frozen by the planner."""

    context = TaskContext(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        input_token_estimate=1,
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_thinking_mode": "disabled",
            "repair_wave": "9-evidence-8aad",
            "strict_no_recovery": True,
        },
    )
    messages = [
        {"role": "system", "content": _prompt(settings.project_root)},
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]
    return context, messages


def _worst_case_response(provider_evidence_ids: list[str]) -> dict[str, Any]:
    fields = [{"key": "X" * 64, "value": "X" * 512} for _ in range(16)]
    return {
        "repairs": [
            {
                "evidence_id": evidence_id,
                "disposition": "new_candidate_required",
                "existing_candidate_ids": ["CAND-" + "X" * 48] * 16,
                "candidate_type": "measurement",
                "canonical_field_code": "X" * 128,
                "sample_id": "X" * 128,
                "test_method_id": "X" * 128,
                "structured_payload": fields,
                "reason": "X" * 256,
                "confidence": 1.0,
            }
            for evidence_id in provider_evidence_ids
        ]
    }


def _build_once(
    *,
    settings: Settings,
    stage2_dir: Path,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> dict[str, Any]:
    source_proposal_path = stage3a_dir / SOURCE_REPAIR_FILENAME
    if _sha256_file(source_proposal_path) != REPAIR_PROPOSAL_SHA256:
        raise EvidenceRepairPlanningError("repair proposal SHA mismatch")
    snapshot_path = stage3a_dir / "stage3a_audit_input_snapshot.jsonl"
    if _sha256_file(snapshot_path) != IMMUTABLE_SNAPSHOT_SHA256:
        raise EvidenceRepairPlanningError("immutable snapshot SHA mismatch")
    ledger_path = stage4_dir / "billable_budget_ledger.json"
    ledger = _read_json(ledger_path)
    actual_usage = {
        key: int(ledger.get(key) or 0)
        for key in ("provider_calls", "input_tokens", "output_tokens")
    }
    if actual_usage != BASELINE_USAGE:
        raise EvidenceRepairPlanningError(f"ledger baseline changed: {actual_usage!r}")
    source_proposal = _read_json(source_proposal_path)
    evidence_ids = sorted(
        str(row["evidence_id"]) for row in source_proposal.get("proposed_repairs") or []
    )
    if len(evidence_ids) != 9 or len(set(evidence_ids)) != 9:
        raise EvidenceRepairPlanningError("repair proposal must contain exactly 9 IDs")
    chunks = _read_jsonl(stage2_dir / "chunks.jsonl")
    context_packs = _read_jsonl(stage2_dir / "candidate_context_packs.jsonl")
    section_map = _read_jsonl(stage2_dir / "section_map.jsonl")
    candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    if len(candidates) != 626:
        raise EvidenceRepairPlanningError("pre-final candidate count changed")
    sources = _source_records(
        evidence_ids=evidence_ids,
        chunks=chunks,
        section_map=section_map,
    )
    matrix = _matrix_rows(
        evidence_ids=evidence_ids,
        sources=sources,
        context_packs=context_packs,
        candidates=candidates,
    )
    deterministic = _deterministic_rows(matrix)
    provider_ids = [row["evidence_id"] for row in matrix if row["llm_required"]]
    payload = _llm_payload(matrix=matrix, candidates=candidates)
    contracts: list[dict[str, Any]] = []
    requests: list[dict[str, Any]] = []
    if provider_ids:
        contract, request = _request_contract(
            settings=settings,
            stage3a_dir=stage3a_dir,
            payload=payload,
        )
        contracts.append(contract)
        requests.append(request)
    worst_case = _worst_case_response(provider_ids)
    worst_case_json_tokens = max(
        1,
        math.ceil(
            len(
                json.dumps(
                    worst_case,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            )
            / 3
        ),
    )
    output_feasibility = {
        "version": "stage3a-evidence-repair-output-feasibility-v1",
        "document_id": DOCUMENT_ID,
        "provider_required_evidence_ids": provider_ids,
        "request_count": len(contracts),
        "required_response_items": len(provider_ids),
        "worst_case_json_tokens": worst_case_json_tokens,
        "output_target_limit": OUTPUT_JSON_TARGET_LIMIT,
        "configured_max_output_tokens": (
            contracts[0]["configured_max_output_tokens"] if contracts else 0
        ),
        "provider_ready": bool(
            not contracts
            or (
                worst_case_json_tokens <= OUTPUT_JSON_TARGET_LIMIT
                and all(row["within_effective_limit"] for row in contracts)
                and all(row["within_planning_target"] for row in contracts)
            )
        ),
        "requires_split": bool(worst_case_json_tokens > OUTPUT_JSON_TARGET_LIMIT),
        "provider_calls": 0,
    }
    if contracts and not output_feasibility["provider_ready"]:
        raise EvidenceRepairPlanningError("repair request is not provider feasible")
    protected_paths = {
        "repair_proposal": source_proposal_path,
        "immutable_snapshot": snapshot_path,
        "r2_results": (stage3a_dir / "stage3a_completeness_audit_v3_execution_r2_results.json"),
        "semantic_results": stage3a_dir / "stage3a_completeness_audit_v3_results.json",
        "semantic_progress": stage3a_dir / "stage3a_completeness_audit_progress.json",
        "r1_reducer": (
            stage3a_dir / "stage3a_completeness_audit_v3_execution_r1_adjudicated_reducer.json"
        ),
        "r2_reducer": (stage3a_dir / "stage3a_completeness_audit_v3_execution_r2_reducer.json"),
        "same_locator_adjudication": (
            stage3a_dir
            / "stage3a_completeness_audit_v3_execution_r1_same_locator_adjudication_v1.json"
        ),
        "pre_final_candidates": stage3a_dir / "extraction_candidates.jsonl",
        "ledger": ledger_path,
        "routing_log": stage3a_dir.parent / "routing_usage.csv",
    }
    missing = [name for name, path in protected_paths.items() if not path.is_file()]
    if missing:
        raise EvidenceRepairPlanningError("missing protected artifacts: " + ",".join(missing))
    protected_hashes = {name: _sha256_file(path) for name, path in protected_paths.items()}
    raw_root = stage3a_dir / "raw_provider_responses"
    raw_execution_dirs = sorted(path.name for path in raw_root.iterdir() if path.is_dir())
    if len(raw_execution_dirs) != 29:
        raise EvidenceRepairPlanningError("R2 raw capture count changed")
    matrix_artifact = {
        "version": "stage3a-evidence-repair-matrix-v1",
        "document_id": DOCUMENT_ID,
        "repair_proposal_sha256": REPAIR_PROPOSAL_SHA256,
        "evidence_count": len(matrix),
        "rows": matrix,
        "provider_calls": 0,
    }
    deterministic_sha = hashlib.sha256(_canonical_jsonl(deterministic)).hexdigest()
    output_sha = hashlib.sha256(_canonical_bytes(output_feasibility)).hexdigest()
    exact_input = sum(int(row["serialized_request_token_count"]) for row in contracts)
    configured_output = sum(int(row["configured_max_output_tokens"]) for row in contracts)
    exact_budget = {
        "provider_attempts": len(contracts),
        "serialized_input_tokens": exact_input,
        "configured_max_output_tokens": configured_output,
        "transport_retry_attempts": 0,
    }
    recommended = {
        "provider_calls": BASELINE_USAGE["provider_calls"] + len(contracts) + CALL_RESERVE,
        "input_tokens": BASELINE_USAGE["input_tokens"]
        + math.ceil(exact_input * INPUT_BILLING_FACTOR),
        "output_tokens": BASELINE_USAGE["output_tokens"]
        + math.ceil(configured_output * OUTPUT_BILLING_FACTOR),
    }
    proposal = {
        "version": "stage3a-evidence-repair-execution-proposal-v1",
        "status": "awaiting_explicit_budget_approval",
        "document_id": DOCUMENT_ID,
        "plan_version": PLAN_VERSION,
        "source_repair_proposal_sha256": REPAIR_PROPOSAL_SHA256,
        "immutable_snapshot_sha256": IMMUTABLE_SNAPSHOT_SHA256,
        "upstream_protected_hashes": protected_hashes,
        "raw_capture_execution_count": len(raw_execution_dirs),
        "pre_final_candidate_count": len(candidates),
        "semantic_parent_unit_count": 155,
        "deterministic_disposition_count": len(deterministic),
        "deterministic_dispositions_sha256": deterministic_sha,
        "provider_required_evidence_ids": provider_ids,
        "request_count": len(contracts),
        "request_contracts": contracts,
        "request_payloads": [payload] if contracts else [],
        "canonical_request_set_sha256": _canonical_json_hash(
            [
                {
                    "canonical_request_sha256": row["canonical_request_sha256"],
                    "cache_key": row["cache_key"],
                }
                for row in contracts
            ]
        ),
        "route_distribution": [
            {
                "model_tier": key[0],
                "thinking_mode": key[1],
                "reasoning_effort": key[2],
                "count": count,
            }
            for key, count in sorted(
                Counter(
                    (
                        row["model_tier"],
                        row["thinking_mode"],
                        row.get("reasoning_effort") or "none",
                    )
                    for row in contracts
                ).items()
            )
        ],
        "output_feasibility_sha256": output_sha,
        "exact_remaining_budget": exact_budget,
        "budget_factors": {
            "input": INPUT_BILLING_FACTOR,
            "output": OUTPUT_BILLING_FACTOR,
            "repair_reserve_calls": CALL_RESERVE,
        },
        "baseline_usage": BASELINE_USAGE,
        "current_approved_caps": CURRENT_APPROVED_CAPS,
        "recommended_cumulative_hard_limits": recommended,
        "recommended_delta_from_current_caps": {
            key: recommended[key] - CURRENT_APPROVED_CAPS[key] for key in recommended
        },
        "transport_retry_included": False,
        "provider_calls": 0,
    }
    return {
        "matrix": matrix_artifact,
        "deterministic": deterministic,
        "output_feasibility": output_feasibility,
        "proposal": proposal,
        "protected_hashes": protected_hashes,
        "raw_execution_dirs": raw_execution_dirs,
        "requests": requests,
    }


def plan_repair_wave(
    *,
    settings: Settings,
    stage2_dir: Path,
    stage3a_dir: Path,
    stage4_dir: Path,
) -> dict[str, Any]:
    """Run three byte-stable zero-call plans and write the approved artifacts."""

    lock_path = stage3a_dir / "run.lock"
    if lock_path.exists():
        raise EvidenceRepairPlanningError("active run.lock blocks repair planning")
    with RunLock(lock_path, "stage3a-repair-wave-8aad-zero-call-plan"):
        runs = [
            _build_once(
                settings=settings,
                stage2_dir=stage2_dir,
                stage3a_dir=stage3a_dir,
                stage4_dir=stage4_dir,
            )
            for _ in range(3)
        ]
        matrix_bytes = [_canonical_bytes(run["matrix"]) for run in runs]
        deterministic_bytes = [_canonical_jsonl(run["deterministic"]) for run in runs]
        output_bytes = [_canonical_bytes(run["output_feasibility"]) for run in runs]
        proposal_bytes = [_canonical_bytes(run["proposal"]) for run in runs]
        if any(
            len(set(values)) != 1
            for values in (
                matrix_bytes,
                deterministic_bytes,
                output_bytes,
                proposal_bytes,
            )
        ):
            raise EvidenceRepairPlanningError("three zero-call plans are not stable")
        matrix_sha = hashlib.sha256(matrix_bytes[0]).hexdigest()
        deterministic_sha = hashlib.sha256(deterministic_bytes[0]).hexdigest()
        output_sha = hashlib.sha256(output_bytes[0]).hexdigest()
        proposal_sha = hashlib.sha256(proposal_bytes[0]).hexdigest()
        provider_ids_sha = _canonical_json_hash(
            runs[0]["proposal"]["provider_required_evidence_ids"]
        )
        stability = {
            "version": "stage3a-evidence-repair-stability-proof-v1",
            "document_id": DOCUMENT_ID,
            "runs": [
                {
                    "run": index,
                    "evidence_matrix_sha256": matrix_sha,
                    "deterministic_dispositions_sha256": deterministic_sha,
                    "output_feasibility_sha256": output_sha,
                    "execution_proposal_sha256": proposal_sha,
                    "provider_evidence_set_sha256": provider_ids_sha,
                    "canonical_request_set_sha256": runs[0]["proposal"][
                        "canonical_request_set_sha256"
                    ],
                    "exact_remaining_budget": runs[0]["proposal"]["exact_remaining_budget"],
                    "protected_hashes": runs[0]["protected_hashes"],
                    "provider_calls": 0,
                }
                for index in range(1, 4)
            ],
            "all_three_identical": True,
            "ledger_unchanged": True,
            "r2_results_unchanged": True,
            "immutable_snapshot_unchanged": True,
            "transport_retry_attempts": 0,
            "provider_calls": 0,
        }
        _write_once_bytes(stage3a_dir / MATRIX_FILENAME, matrix_bytes[0])
        _write_once_bytes(
            stage3a_dir / DETERMINISTIC_FILENAME,
            deterministic_bytes[0],
        )
        _write_once_bytes(
            stage3a_dir / OUTPUT_FEASIBILITY_FILENAME,
            output_bytes[0],
        )
        _write_once_bytes(stage3a_dir / PROPOSAL_FILENAME, proposal_bytes[0])
        _write_once_bytes(stage3a_dir / STABILITY_FILENAME, _canonical_bytes(stability))
        after = _build_once(
            settings=settings,
            stage2_dir=stage2_dir,
            stage3a_dir=stage3a_dir,
            stage4_dir=stage4_dir,
        )
        if after["protected_hashes"] != runs[0]["protected_hashes"]:
            raise EvidenceRepairPlanningError("protected upstream artifacts changed")
        return {
            "status": "awaiting_explicit_budget_approval",
            "document_id": DOCUMENT_ID,
            "evidence_matrix_sha256": matrix_sha,
            "deterministic_dispositions_sha256": deterministic_sha,
            "output_feasibility_sha256": output_sha,
            "execution_proposal_sha256": proposal_sha,
            "stability_proof_sha256": _sha256_file(stage3a_dir / STABILITY_FILENAME),
            "deterministic_disposition_count": len(runs[0]["deterministic"]),
            "provider_required_evidence_count": len(
                runs[0]["proposal"]["provider_required_evidence_ids"]
            ),
            "request_count": runs[0]["proposal"]["request_count"],
            "exact_remaining_budget": runs[0]["proposal"]["exact_remaining_budget"],
            "recommended_cumulative_hard_limits": runs[0]["proposal"][
                "recommended_cumulative_hard_limits"
            ],
            "provider_calls": 0,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    project_root = args.project_root.resolve()
    settings = Settings(project_root=project_root)
    root = project_root / "data" / "real_data" / "literature"
    result = plan_repair_wave(
        settings=settings,
        stage2_dir=root / "03_stage2" / "documents" / "real" / DOCUMENT_ID,
        stage3a_dir=root / "04_stage3a" / "documents" / "real" / DOCUMENT_ID,
        stage4_dir=root / "10_stage4b1" / "documents" / "real" / DOCUMENT_ID,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
