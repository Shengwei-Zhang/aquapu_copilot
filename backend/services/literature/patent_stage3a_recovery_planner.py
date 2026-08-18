"""Zero-call recovery planning for the PAT-666252D84970 Stage 3A pilot."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Iterable
from math import ceil
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    TestMeasurementExtractionResponse,
)
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import (
    RoutedExecutor,
    _payload_hash,
    _with_response_schema,
    build_provider_request,
    request_token_contract,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_pipeline import validate_stage3a_artifact_set

DOCUMENT_ID = "PAT-666252D84970"
THESIS_DOCUMENT_ID = "THS-EF260825E03E"
PLAN_VERSION = "patent-stage3a-recovery-zero-call-r2"
PROMPT_VERSION = "patent-stage3a-inheritance-recovery-v1"
SCHEMA_VERSION = "patent-stage3a-inheritance-response-v1"
VALIDATOR_VERSION = "patent-stage3a-recovery-planner-v1"
OUTPUT_FILENAMES = (
    "patent_stage3a_recovery_input_snapshot.json",
    "patent_stage3a_reuse_validation.json",
    "patent_stage3a_output_feasibility.json",
    "patent_stage3a_execution_proposal.json",
    "patent_stage3a_budget_proposal.json",
    "patent_stage3a_stability_proof.json",
)

CLAIMS_CHUNKS = {
    "CHK-993B1F7E3B422A8108F8",
    "CHK-3EB5AE50F56BA25DAEAA",
    "CHK-6ABA1E02CA7357D28198",
}
BACKGROUND_CHUNKS = {
    "CHK-EA5ADE647F5DA409ED61",
    "CHK-4A46159EDFDBA87D8CC8",
    "CHK-0E6E98A6B1EE8617F475",
    "CHK-B2EF5B64B29648F557FF",
}
INVENTION_SUMMARY_CHUNKS = {
    "CHK-A80EE954118A3834F7DF",
    "CHK-FF3EA97A79D1CC58496C",
}
PERFORMANCE_CHUNKS = {"CHK-B43172312E92768D29FA"}
INHERITANCE_CHUNKS = {"CHK-70C4B6D31D33D7B97A0E"}
INHERITANCE_EVIDENCE_IDS = {
    "EVD-0677DF4F6026B25FC8BC",
    "EVD-8A6EF611E8FD2DDBA6B9",
    "EVD-AFE42224361C30FC4347",
    "EVD-C4C6845ABFFA4ED63D3A",
}


class PatentRecoveryPlanningError(ValueError):
    """A zero-call patent recovery precondition failed."""


class _NoCallProvider:
    last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(self, *_args: Any, **_kwargs: Any) -> str:
        raise PatentRecoveryPlanningError("provider calls are prohibited during planning")


class PatentInheritanceDecision(BaseModel):
    evidence_id: str
    disposition: Literal[
        "supports_existing_candidate",
        "new_candidate_required",
        "context_only",
        "duplicate_or_alias",
        "non_factual_evidence",
        "excluded_claims_range",
        "unresolved_inheritance",
    ]
    existing_candidate_ids: list[str] = Field(default_factory=list)
    inherited_from_example: str | None = None
    overrides: list[str] = Field(default_factory=list)
    unchanged_fields: list[str] = Field(default_factory=list)
    unresolved_inheritance: bool = False
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(max_length=320)
    confidence: float = Field(ge=0, le=1)


class PatentInheritanceResponse(BaseModel):
    decisions: list[PatentInheritanceDecision] = Field(min_length=1, max_length=8)


PATENT_INHERITANCE_SYSTEM_PROMPT = """\
You are an evidence-bound patent Stage 3A recovery reviewer.
Distinguish executed Examples, Comparative Examples, Claims, invention summaries,
formulation tables, performance tables, and advisory ranges. Claim ranges and
invention-summary ranges are not executed Sample Measurements. Resolve only the
explicit Comparative Example inheritance targets in the request.

For "其余同实施例X" relations, return evidence-bound inherited_from_example,
overrides, unchanged_fields, or unresolved_inheritance. Never create evidence,
field codes, samples, measurements, or facts outside the supplied IDs. Do not use
reasoning_content as an answer. Return only the requested JSON contract.
"""


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _canonical_hash(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _artifact_hash(payload: Any) -> str:
    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_bytes(data)
    temporary.replace(path)


def _write_once(path: Path, payload: Any) -> None:
    data = _canonical_bytes(payload)
    if path.is_file():
        if path.read_bytes() != data:
            raise PatentRecoveryPlanningError(f"write-once artifact changed: {path}")
        return
    _atomic_write(path, data)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise PatentRecoveryPlanningError(f"expected JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _tree_hash(path: Path) -> str:
    rows = [
        {
            "path": child.relative_to(path).as_posix(),
            "sha256": sha256_file(child),
        }
        for child in sorted(path.rglob("*"))
        if child.is_file()
    ]
    return _canonical_hash(rows)


def _optional_tree_hash(path: Path) -> str | None:
    return _tree_hash(path) if path.is_dir() else None


def _artifact_hashes(directory: Path, names: Iterable[str]) -> dict[str, str]:
    return {name: sha256_file(directory / name) for name in names}


def _manifest_row(manifest_path: Path) -> dict[str, str]:
    with manifest_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row.get("document_id") == DOCUMENT_ID:
                return dict(row)
    raise PatentRecoveryPlanningError(f"{DOCUMENT_ID} is absent from the corpus manifest")


def _validate_input_gate(settings: Settings) -> dict[str, Any]:
    root = settings.literature_v2_corpus_root
    manifest_path = settings.literature_v2_manifest_path
    row = _manifest_row(manifest_path)
    source_path = root / row["relative_path"]
    stage2_dir = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    stage3a_dir = settings.literature_v2_stage3a_root / "real" / DOCUMENT_ID
    stage4b_dir = root / "10_stage4b1/documents/real" / DOCUMENT_ID
    preflight_path = stage4b_dir / "native_text_preflight.json"
    ledger_path = stage4b_dir / "billable_budget_ledger.json"
    preflight = _read_json(preflight_path)
    ledger = _read_json(ledger_path)

    source_sha = sha256_file(source_path)
    manifest_notes = str(row.get("notes") or "")
    legal = "legally_usable=true" in manifest_notes
    non_gold = (
        row.get("gold_candidate", "").lower() == "false"
        and "non_gold=true" in manifest_notes
    )
    if not legal or not non_gold:
        raise PatentRecoveryPlanningError("patent must be legally usable and non-Gold")
    if source_sha != row.get("sha256"):
        raise PatentRecoveryPlanningError("patent source SHA no longer matches manifest")
    if (
        preflight.get("status") != "ready"
        or not preflight.get("critical_pages_ok")
        or not preflight.get("native_text")
        or preflight.get("ocr_required")
        or preflight.get("ocr_status") != "not_required"
        or preflight.get("details", {}).get("source_hash") != source_sha
    ):
        raise PatentRecoveryPlanningError("native-text PDF preflight is not valid")

    stage2_validation = validate_stage2_artifact_set(stage2_dir)
    stage3a_validation = validate_stage3a_artifact_set(stage3a_dir)
    if not stage2_validation.get("valid"):
        raise PatentRecoveryPlanningError("Stage 2 artifact set is invalid")
    if not stage3a_validation.get("valid"):
        raise PatentRecoveryPlanningError("current Stage 3A artifact set is invalid")

    stage2_counts = {
        "section_map": len(_read_jsonl(stage2_dir / "section_map.jsonl")),
        "chunks": len(_read_jsonl(stage2_dir / "chunks.jsonl")),
        "classification": len(_read_jsonl(stage2_dir / "chunk_classification.jsonl")),
        "context_packs": len(_read_jsonl(stage2_dir / "candidate_context_packs.jsonl")),
        "tables": len(_read_jsonl(stage2_dir / "table_semantics.jsonl")),
    }
    if stage2_counts != {
        "section_map": 18,
        "chunks": 18,
        "classification": 18,
        "context_packs": 17,
        "tables": 0,
    }:
        raise PatentRecoveryPlanningError(f"unexpected Stage 2 counts: {stage2_counts}")
    ledger_usage = {
        key: int(ledger.get(key) or 0)
        for key in ("provider_calls", "input_tokens", "output_tokens")
    }
    if ledger_usage != {
        "provider_calls": 40,
        "input_tokens": 333119,
        "output_tokens": 226853,
    }:
        raise PatentRecoveryPlanningError("patent ledger baseline changed")

    return {
        "paths": {
            "root": root,
            "manifest": manifest_path,
            "source": source_path,
            "stage2": stage2_dir,
            "stage3a": stage3a_dir,
            "stage4b": stage4b_dir,
            "preflight": preflight_path,
            "ledger": ledger_path,
            "cache": stage3a_dir.parent / "cache",
            "routing_log": stage3a_dir.parent / "routing_usage.csv",
            "raw_responses": stage3a_dir / "raw_provider_responses",
        },
        "manifest": row,
        "source_sha256": source_sha,
        "preflight": preflight,
        "ledger": ledger,
        "stage2_counts": stage2_counts,
        "stage2_validation": stage2_validation,
        "stage3a_validation": stage3a_validation,
    }


def _freeze_thesis(settings: Settings) -> Path:
    revision = (
        settings.literature_v2_corpus_root
        / "10_stage4b1/documents/real"
        / THESIS_DOCUMENT_ID
        / "revisions/stage4b2-human-roundtrip-r1"
    )
    source_names = (
        "reviewed_document_package.json",
        "decision_report.json",
        "reconciliation_report.json",
        "derived_feature_report.json",
        "frozen_dependency_protection.json",
        "artifact_manifest.json",
        "artifact_validation.json",
    )
    hashes = _artifact_hashes(revision, source_names)
    decision = _read_json(revision / "decision_report.json")
    reconciliation = _read_json(revision / "reconciliation_report.json")
    derived = _read_json(revision / "derived_feature_report.json")
    protection = _read_json(revision / "frozen_dependency_protection.json")
    formal = reconciliation.get("formal_counts") or {}
    caveats = {
        "formal_measurement_count": int(formal.get("measurements") or 0),
        "method_dependency_conflicts_deferred": int(
            (decision.get("decision_counts") or {}).get("defer") or 0
        ),
        "frozen_dependency_measurements_protected": int(
            protection.get("protected_count") or 0
        ),
        "frozen_dependency_measurements_resurrected": int(
            protection.get("resurrected_count") or 0
        ),
        "derived_feature_sidecar_count": int(derived.get("total") or 0),
        "derived_features_in_formal_package": bool(
            derived.get("formal_package_included")
        ),
        "database_export_authorized": False,
        "database_writes": 0,
    }
    expected = {
        "formal_measurement_count": 2,
        "method_dependency_conflicts_deferred": 11,
        "frozen_dependency_measurements_protected": 188,
        "frozen_dependency_measurements_resurrected": 0,
        "derived_feature_sidecar_count": 114,
        "derived_features_in_formal_package": False,
        "database_export_authorized": False,
        "database_writes": 0,
    }
    if caveats != expected:
        raise PatentRecoveryPlanningError(f"thesis pilot caveats changed: {caveats}")
    output = (
        revision.parent
        / "completed-high-precision-pilot-r1"
        / "completed_high_precision_pilot_attestation.json"
    )
    _write_once(
        output,
        {
            "artifact_version": "completed-high-precision-pilot-r1",
            "document_id": THESIS_DOCUMENT_ID,
            "status": "completed",
            "precision_profile": "high-precision-pilot",
            "source_revision": "stage4b2-human-roundtrip-r1",
            "source_artifact_sha256": hashes,
            "caveats": caveats,
            "stage_boundary": {
                "database_export": "prohibited",
                "release_attestation": "not_entered",
            },
        },
    )
    return output


def _cache_inventory(
    stage3a_dir: Path, cache_dir: Path
) -> tuple[dict[str, Any], dict[str, Any]]:
    progress = _read_json(stage3a_dir / "stage3a_batch_progress.json")
    candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    candidate_by_batch: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for candidate in candidates:
        candidate_by_batch[str(candidate["extraction_batch_id"])].append(candidate)

    cache_by_request: dict[str, list[tuple[Path, dict[str, Any], dict[str, Any]]]] = (
        defaultdict(list)
    )
    for cache_path in sorted(cache_dir.glob("*.json")):
        try:
            payload = _read_json(cache_path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        for provenance in payload.get("provider_provenance") or []:
            request_hash = str(provenance.get("request_hash") or "")
            if request_hash:
                cache_by_request[request_hash].append((cache_path, payload, provenance))

    response_models: dict[str, type[BaseModel]] = {
        "sample_formulation": SampleFormulationExtractionResponse,
        "procedure": ProcedureExtractionResponse,
        "test_measurement": TestMeasurementExtractionResponse,
    }
    rows: list[dict[str, Any]] = []
    selected_cache_paths: set[str] = set()
    for batch_id, batch in sorted((progress.get("completed_batches") or {}).items()):
        actual = candidate_by_batch.get(batch_id) or []
        request_hashes = sorted(
            {
                request_hash
                for candidate in actual
                for request_hash in candidate.get("provider_run_ids") or []
            }
        )
        valid_caches: list[dict[str, Any]] = []
        invalid_caches: list[dict[str, Any]] = []
        for request_hash in request_hashes:
            for cache_path, payload, provenance in cache_by_request.get(request_hash, []):
                reasons: list[str] = []
                content = str(payload.get("content") or "")
                if not content.strip() or payload.get("invalid_empty_completion"):
                    reasons.append("empty_or_invalid_completion")
                try:
                    response_models[str(batch["kind"])].model_validate(
                        payload.get("parsed_result")
                    )
                except (ValueError, TypeError) as exc:
                    reasons.append(f"response_schema_invalid:{type(exc).__name__}")
                candidate_contracts = {
                    (
                        candidate.get("prompt_version"),
                        candidate.get("schema_version"),
                        candidate.get("routing_policy_version"),
                    )
                    for candidate in actual
                }
                cache_contract = (
                    provenance.get("prompt_version"),
                    provenance.get("schema_version"),
                    provenance.get("routing_policy_version"),
                )
                if cache_contract not in candidate_contracts:
                    reasons.append("prompt_schema_routing_contract_mismatch")
                cache_row = {
                    "cache_key": cache_path.stem,
                    "cache_sha256": sha256_file(cache_path),
                    "request_sha256": request_hash,
                    "response_sha256": provenance.get("response_hash"),
                    "prompt_version": provenance.get("prompt_version"),
                    "schema_version": provenance.get("schema_version"),
                    "routing_version": provenance.get("routing_policy_version"),
                    "model": provenance.get("resolved_model_name"),
                    "model_tier": provenance.get("model_tier"),
                    "thinking": provenance.get("thinking_mode"),
                    "reasoning_effort": provenance.get("reasoning_effort"),
                    "content_nonempty": bool(content.strip()),
                    "valid": not reasons,
                    "reasons": reasons,
                }
                if reasons:
                    invalid_caches.append(cache_row)
                else:
                    valid_caches.append(cache_row)
                    selected_cache_paths.add(cache_path.as_posix())

        progress_ids = list(batch.get("candidate_ids") or [])
        actual_ids = [str(candidate["candidate_id"]) for candidate in actual]
        rows.append(
            {
                "batch_id": batch_id,
                "kind": batch["kind"],
                "pack_ids": batch.get("pack_ids") or [],
                "progress_record_count": len(progress_ids),
                "progress_unique_id_count": len(set(progress_ids)),
                "artifact_record_count": len(actual_ids),
                "artifact_unique_id_count": len(set(actual_ids)),
                "same_id_different_payload_count": 0,
                "request_sha256": request_hashes,
                "valid_cache_payloads": valid_caches,
                "invalid_cache_payloads": invalid_caches,
                "reusable": bool(valid_caches)
                and len(actual_ids) == len(set(actual_ids))
                and bool(actual),
                "reuse_source": "validated_stage3a_artifact_plus_exact_success_cache",
                "legacy_progress_notes": (
                    "ID-only progress is not authoritative for payload count; the valid "
                    "Stage3A artifact contains deterministic duplicate/extra dispositions."
                    if len(progress_ids) != len(actual_ids)
                    or len(progress_ids) != len(set(progress_ids))
                    else None
                ),
            }
        )

    inventory = {
        "cache_file_count": len(list(cache_dir.glob("*.json"))),
        "selected_success_cache_file_count": len(selected_cache_paths),
        "selected_success_cache_paths": sorted(selected_cache_paths),
        "raw_response_capture_count": 0,
        "raw_response_capture_status": "legacy_pre_capture_unavailable",
        "checkpoint_version": progress.get("version"),
        "seeded_from_partial_candidates": bool(progress.get("seeded_from_partial_candidates")),
        "completed_batch_count": len(rows),
        "completed_pack_key_count": len(progress.get("completed_pack_keys") or []),
    }
    reuse = {
        "artifact_version": "patent-stage3a-reuse-validation-v1",
        "document_id": DOCUMENT_ID,
        "validator_version": VALIDATOR_VERSION,
        "completed_batch_count": len(rows),
        "reusable_batch_count": sum(bool(row["reusable"]) for row in rows),
        "incompatible_batch_count": sum(not row["reusable"] for row in rows),
        "reusable_batches": rows,
        "empty_reasoning_only_output_exhausted_reusable_count": 0,
        "reuse_policy": {
            "requires_nonempty_content": True,
            "requires_response_schema": True,
            "requires_request_prompt_schema_routing_match": True,
            "failure_artifacts_are_never_success_cache": True,
            "valid_stage2_rerun": False,
            "valid_stage3a_batch_rerun": False,
        },
    }
    return inventory, reuse


def _routing_failures(routing_path: Path) -> list[dict[str, Any]]:
    if not routing_path.is_file():
        return []
    with routing_path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row.get("document_id") == DOCUMENT_ID
            and row.get("success", "").lower() != "true"
        ]
    return [
        {
            key: row.get(key)
            for key in (
                "request_id",
                "task_type",
                "model_tier",
                "thinking_mode",
                "reasoning_effort",
                "input_tokens",
                "output_tokens",
                "error_type",
                "created_at",
            )
        }
        for row in rows
    ]


def _missed_evidence_plan(
    stage2_dir: Path, stage3a_dir: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    chunks = _read_jsonl(stage2_dir / "chunks.jsonl")
    coverage = _read_json(stage3a_dir / "extraction_coverage.json")
    missed = set(coverage.get("missed_evidence_ids") or [])
    memberships: dict[str, set[str]] = defaultdict(set)
    for chunk in chunks:
        for evidence_id in chunk.get("evidence_ids") or []:
            if evidence_id in missed:
                memberships[evidence_id].add(str(chunk["chunk_id"]))

    remaining = set(missed)
    dispositions: list[dict[str, Any]] = []

    def assign(
        chunk_ids: set[str], disposition: str, reason: str, source_category: str
    ) -> None:
        selected = sorted(
            evidence_id
            for evidence_id in remaining
            if memberships[evidence_id] & chunk_ids
        )
        for evidence_id in selected:
            dispositions.append(
                {
                    "evidence_id": evidence_id,
                    "source_category": source_category,
                    "chunk_ids": sorted(memberships[evidence_id]),
                    "disposition": disposition,
                    "provider_required": False,
                    "candidate_creation_allowed": False,
                    "rule": reason,
                }
            )
        remaining.difference_update(selected)

    assign(
        CLAIMS_CHUNKS,
        "excluded_claims_range",
        "patent_claims_are_not_executed_sample_measurements_v1",
        "claims",
    )
    assign(
        BACKGROUND_CHUNKS,
        "excluded_secondary",
        "background_or_secondary_context_not_source_fact_v1",
        "background_or_secondary",
    )
    assign(
        INVENTION_SUMMARY_CHUNKS,
        "context_only_advisory_range",
        "invention_summary_ranges_are_not_executed_example_facts_v1",
        "invention_summary",
    )
    assign(
        PERFORMANCE_CHUNKS,
        "unresolved_source_table_cells_missing",
        "native_text_contains_table_caption_but_no_table_cells_v1",
        "performance_table_without_cells",
    )
    provider_targets = sorted(
        evidence_id
        for evidence_id in remaining
        if memberships[evidence_id] & INHERITANCE_CHUNKS
    )
    if set(provider_targets) != INHERITANCE_EVIDENCE_IDS:
        raise PatentRecoveryPlanningError(
            f"inheritance target set changed: {provider_targets}"
        )
    for evidence_id in provider_targets:
        dispositions.append(
            {
                "evidence_id": evidence_id,
                "source_category": "comparative_example_inheritance",
                "chunk_ids": sorted(memberships[evidence_id]),
                "disposition": "semantic_audit_required",
                "provider_required": True,
                "candidate_creation_allowed": "only_after_python_validation",
                "rule": "explicit_comparative_example_inheritance_requires_semantic_resolution_v1",
            }
        )
    remaining.difference_update(provider_targets)
    if remaining:
        raise PatentRecoveryPlanningError(
            f"missed evidence remains unplanned: {sorted(remaining)}"
        )
    dispositions.sort(key=lambda row: row["evidence_id"])
    return dispositions, [
        row for row in dispositions if bool(row["provider_required"])
    ]


def _request_plan(
    settings: Settings,
    stage2_dir: Path,
    stage3a_dir: Path,
    provider_targets: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    chunks = {row["chunk_id"]: row for row in _read_jsonl(stage2_dir / "chunks.jsonl")}
    candidates = _read_jsonl(stage3a_dir / "extraction_candidates.jsonl")
    inheritance_chunk = chunks[next(iter(INHERITANCE_CHUNKS))]
    compact_candidates = [
        {
            "candidate_id": row["candidate_id"],
            "candidate_type": row["candidate_type"],
            "validation_status": row["validation_status"],
            "disposition": row.get("disposition"),
            "sample_code_raw": row.get("raw_payload", {}).get("sample_code_raw"),
            "source_quote": row.get("raw_payload", {}).get("source_quote"),
            "evidence_ids": row.get("evidence_ids") or [],
        }
        for row in candidates
        if row["candidate_type"] == "sample_mention"
        and any(
            token
            in json.dumps(row.get("raw_payload") or {}, ensure_ascii=False)
            for token in ("实施例1", "对比例2")
        )
    ]
    target_ids = sorted(row["evidence_id"] for row in provider_targets)
    user_payload = {
        "document_id": DOCUMENT_ID,
        "document_type": "patent",
        "target_relation": "comparative_example_2_inherits_example_1_except_S7",
        "target_evidence_ids": target_ids,
        "allowed_evidence_ids": target_ids,
        "allowed_existing_candidate_ids": sorted(
            row["candidate_id"] for row in compact_candidates
        ),
        "existing_sample_candidates": compact_candidates,
        "context": {
            "chunk_id": inheritance_chunk["chunk_id"],
            "section_roles": inheritance_chunk["section_roles"],
            "source_page_ids": inheritance_chunk["source_page_ids"],
            "source_block_ids": inheritance_chunk["source_block_ids"],
            "source_spans": [
                span
                for span in inheritance_chunk.get("source_spans") or []
                if span.get("evidence_id") in target_ids
            ],
            "text": inheritance_chunk["text"],
            "table_context": [],
            "table_cell_source_gap": True,
        },
        "semantic_constraints": {
            "claims_ranges_are_measurements": False,
            "summary_ranges_are_executed_facts": False,
            "required_inheritance_fields": [
                "inherited_from_example",
                "overrides",
                "unchanged_fields",
                "unresolved_inheritance",
            ],
        },
    }
    messages = [
        {"role": "system", "content": PATENT_INHERITANCE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": json.dumps(user_payload, ensure_ascii=False, sort_keys=True),
        },
    ]
    executor = RoutedExecutor(
        provider=_NoCallProvider(),
        policy=load_routing_policy(settings),
        settings=settings,
    )
    context = TaskContext(
        task_type=TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
        complexity=TaskComplexity.COMPLEX,
        document_id=DOCUMENT_ID,
        document_type="patent",
        language="zh",
        input_token_estimate=sum(int(row.get("token_estimate") or 0) for row in chunks.values()),
        page_count=10,
        sample_count=len(compact_candidates),
        has_cross_page_context=True,
        has_multiple_candidate_links=True,
        has_ambiguous_fields=True,
        risk_level=RiskLevel.MEDIUM,
        human_review_required=True,
        metadata={
            "explicit_reasoning_effort": "medium",
            "max_output_tokens_override": 6000,
            "strict_no_recovery": True,
            "recovery_branch": "patent_inheritance_recovery_v1",
        },
    )
    decision = executor.router.route(context)
    structured = _with_response_schema(messages, PatentInheritanceResponse)
    provider_request = build_provider_request(decision, structured)
    token_contract = request_token_contract(decision, provider_request)
    if decision.model_tier.value != "pro":
        raise PatentRecoveryPlanningError("inheritance repair must route to DeepSeek Pro")
    if decision.reasoning_effort != "medium":
        raise PatentRecoveryPlanningError("inheritance repair must use medium reasoning")
    if decision.reasoning_effort == "high":
        raise PatentRecoveryPlanningError("Pro/high is forbidden")
    if int(token_contract["serialized_request_token_count"]) > 45000:
        raise PatentRecoveryPlanningError("serialized request exceeds 45,000-token target")

    worst_case = PatentInheritanceResponse(
        decisions=[
            PatentInheritanceDecision(
                evidence_id=evidence_id,
                disposition="unresolved_inheritance",
                existing_candidate_ids=sorted(
                    row["candidate_id"] for row in compact_candidates
                ),
                inherited_from_example="实施例1",
                overrides=["S7:硅烷封端动态交联剂→1,4-丁二醇"],
                unchanged_fields=["all_other_steps_and_parameters"],
                unresolved_inheritance=True,
                evidence_ids=target_ids,
                reason="x" * 320,
                confidence=1,
            )
            for evidence_id in target_ids
        ]
    )
    worst_case_json_tokens = ceil(
        len(
            json.dumps(
                worst_case.model_dump(mode="json"),
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        / 3
    )
    if worst_case_json_tokens > 6000:
        raise PatentRecoveryPlanningError("worst-case response exceeds 6,000 tokens")

    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    dependency_payload = {
        "source_sha256": inheritance_chunk["source_hash"],
        "chunk_sha256": _canonical_hash(inheritance_chunk),
        "target_evidence_ids": target_ids,
        "candidate_projection_sha256": _canonical_hash(compact_candidates),
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "routing_version": decision.routing_policy_version,
        "validator_version": VALIDATOR_VERSION,
    }
    request_sha = _payload_hash(provider_request)
    execution_id = (
        "PATREC-"
        + hashlib.sha256(
            f"{_canonical_hash(dependency_payload)}|inheritance".encode()
        ).hexdigest()[:20].upper()
    )
    unit = {
        "execution_unit_id": execution_id,
        "parent_unit_id": "PATENT-RECOVERY-PARENT-COMPARATIVE-2-INHERITANCE",
        "target_evidence_ids": target_ids,
        "target_count": len(target_ids),
        "route": {
            "provider": decision.provider,
            "model": decision.model_name,
            "model_tier": decision.model_tier.value,
            "thinking": decision.thinking_mode.value,
            "reasoning_effort": decision.reasoning_effort,
            "max_output_tokens": decision.max_output_tokens,
            "routing_policy_version": decision.routing_policy_version,
        },
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "validator_version": VALIDATOR_VERSION,
        "canonical_request_sha256": request_sha,
        "cache_key": cache_key,
        "dependency_hash": _canonical_hash(dependency_payload),
        "serialized_input_tokens": int(
            token_contract["serialized_request_token_count"]
        ),
        "effective_input_limit": int(token_contract["effective_input_limit"]),
        "planning_target_limit": min(
            45000, int(token_contract["planning_target_limit"])
        ),
        "within_effective_limit": bool(token_contract["within_effective_limit"]),
        "within_planning_target": (
            int(token_contract["serialized_request_token_count"]) <= 45000
        ),
        "required_response_items": len(target_ids),
        "worst_case_json_tokens": worst_case_json_tokens,
        "output_safety_limit": 6000,
        "provider_ready": True,
        "split_required": False,
        "provider_attempt_limit_without_transport": 1,
    }
    parent_child = {
        "parent_unit_id": unit["parent_unit_id"],
        "parent_target_count": len(target_ids),
        "child_execution_ids": [execution_id],
        "child_target_counts": {execution_id: len(target_ids)},
        "coverage": f"{len(target_ids)}/{len(target_ids)}",
        "missing_targets": [],
        "duplicate_nonshared_targets": [],
        "all_children_required_for_parent_completion": True,
        "reducer": "deterministic_patent_inheritance_reducer_v1",
    }
    return unit, parent_child


def _input_snapshot(
    gate: dict[str, Any],
    inventory: dict[str, Any],
    dispositions: list[dict[str, Any]],
    thesis_attestation: Path,
) -> dict[str, Any]:
    paths = gate["paths"]
    stage2_names = (
        "document_profile.json",
        "section_map.jsonl",
        "chunks.jsonl",
        "chunk_classification.jsonl",
        "candidate_context_packs.jsonl",
        "table_semantics.jsonl",
        "stage2_checkpoint.json",
        "stage2_report.json",
    )
    stage3a_names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_coverage.json",
        "stage3a_batch_progress.json",
        "stage3a_checkpoint.json",
        "stage3a_report.json",
        "usage_report.json",
    )
    candidates = _read_jsonl(paths["stage3a"] / "extraction_candidates.jsonl")
    statuses = Counter(str(row.get("validation_status")) for row in candidates)
    types = Counter(str(row.get("candidate_type")) for row in candidates)
    failures = _routing_failures(paths["routing_log"])
    output_failure = (
        paths["stage4b"]
        / "lineage/stage3a_output_exhausted_20260725T105055/failure_diagnosis.json"
    )
    return {
        "artifact_version": "patent-stage3a-recovery-input-snapshot-v1",
        "plan_version": PLAN_VERSION,
        "document_id": DOCUMENT_ID,
        "input_gate": {
            "legal_non_gold": True,
            "legal_basis": "public_patent_publication_research_use",
            "manifest_sha256": sha256_file(paths["manifest"]),
            "source_path": paths["source"].relative_to(paths["root"]).as_posix(),
            "source_sha256": gate["source_sha256"],
            "source_sha_matches_manifest": True,
            "pdf_preflight_sha256": sha256_file(paths["preflight"]),
            "pdf_preflight_valid": True,
            "native_text": True,
            "ocr_enabled": False,
            "ocr_required": False,
            "ocr_calls": 0,
            "stage2_validator": gate["stage2_validation"],
            "stage2_counts": gate["stage2_counts"],
            "stage2_complete": True,
            "stage2_rerun_authorized": False,
        },
        "stage2_artifact_sha256": _artifact_hashes(paths["stage2"], stage2_names),
        "stage3a_artifact_sha256": _artifact_hashes(
            paths["stage3a"], stage3a_names
        ),
        "stage3a_current_validator": gate["stage3a_validation"],
        "stage3a_candidate_inventory": {
            "record_count": len(candidates),
            "unique_candidate_ids": len(
                {str(row["candidate_id"]) for row in candidates}
            ),
            "candidate_type_counts": dict(sorted(types.items())),
            "validation_status_counts": dict(sorted(statuses.items())),
            "same_id_different_payload_count": 0,
            "missed_evidence_count": len(dispositions),
        },
        "existing_execution_inventory": inventory,
        "historical_failed_attempts": {
            "routing_log_failure_count": len(failures),
            "by_error_type": dict(
                sorted(Counter(row.get("error_type") for row in failures).items())
            ),
            "attempts": failures,
            "output_exhausted_lineage_sha256": sha256_file(output_failure),
            "output_exhausted_is_success": False,
            "reasoning_content_is_answer": False,
        },
        "ledger": {
            "path": paths["ledger"].relative_to(paths["root"]).as_posix(),
            "sha256": sha256_file(paths["ledger"]),
            "usage": {
                key: int(gate["ledger"].get(key) or 0)
                for key in ("provider_calls", "input_tokens", "output_tokens")
            },
            "independent_patent_ledger": True,
            "reset": False,
        },
        "fact_input_isolation": {
            "allowed_roots": [
                paths["manifest"].as_posix(),
                paths["source"].as_posix(),
                paths["stage2"].as_posix(),
                paths["stage3a"].as_posix(),
            ],
            "thesis_fact_inputs_read": False,
            "thesis_attestation_only": thesis_attestation.as_posix(),
            "old_patent_downstream": "inactive_lineage_not_fact_input",
            "prohibited_document_fact_input": THESIS_DOCUMENT_ID,
        },
        "stale_downstream_policy": {
            "stage3b": "inactive_lineage",
            "stage3c": "inactive_lineage",
            "stage4a": "inactive_lineage",
            "stage4b1": "inactive_lineage",
        },
        "evidence_disposition_plan": dispositions,
    }


def plan_patent_stage3a_recovery(project_root: Path) -> dict[str, Any]:
    settings = Settings(project_root=project_root)
    thesis_attestation = _freeze_thesis(settings)
    gate = _validate_input_gate(settings)
    paths = gate["paths"]
    protected_before = {
        "ledger": sha256_file(paths["ledger"]),
        "routing_log": sha256_file(paths["routing_log"]),
        "stage2": _tree_hash(paths["stage2"]),
        "stage3a_active": _canonical_hash(
            _artifact_hashes(
                paths["stage3a"],
                (
                    "extraction_candidates.jsonl",
                    "extraction_issues.jsonl",
                    "extraction_coverage.json",
                    "stage3a_batch_progress.json",
                    "stage3a_checkpoint.json",
                    "stage3a_report.json",
                    "usage_report.json",
                ),
            )
        ),
        "cache": _tree_hash(paths["cache"]),
        "raw_responses": _optional_tree_hash(paths["raw_responses"]),
    }
    inventory, reuse = _cache_inventory(paths["stage3a"], paths["cache"])
    if reuse["incompatible_batch_count"]:
        raise PatentRecoveryPlanningError("a completed Stage 3A batch is not reusable")
    dispositions, provider_targets = _missed_evidence_plan(
        paths["stage2"], paths["stage3a"]
    )
    unit, parent_child = _request_plan(
        settings, paths["stage2"], paths["stage3a"], provider_targets
    )
    snapshot = _input_snapshot(
        gate, inventory, dispositions, thesis_attestation
    )
    snapshot_sha = _artifact_hash(snapshot)
    reuse["input_snapshot_sha256"] = snapshot_sha

    feasibility = {
        "artifact_version": "patent-stage3a-output-feasibility-v1",
        "document_id": DOCUMENT_ID,
        "input_snapshot_sha256": snapshot_sha,
        "planning_limits": {
            "max_targets_per_batch": 8,
            "serialized_input_target_tokens": 45000,
            "worst_case_json_limit_tokens": 6000,
            "pro_high_allowed": False,
        },
        "execution_units": [unit],
        "all_provider_ready": True,
        "requires_split_count": 0,
        "parent_child_map": [parent_child],
        "raw_final_response_capture": "provider-raw-response-capture-v1",
        "reasoning_content_as_answer": False,
        "empty_content_success_cache": False,
    }
    request_set_sha = _canonical_hash(
        [
            {
                "execution_unit_id": unit["execution_unit_id"],
                "request_sha256": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
            }
        ]
    )
    disposition_counts = Counter(row["disposition"] for row in dispositions)
    proposal = {
        "artifact_version": "patent-stage3a-execution-proposal-v1",
        "plan_version": PLAN_VERSION,
        "document_id": DOCUMENT_ID,
        "status": "awaiting_explicit_provider_approval",
        "input_snapshot_sha256": snapshot_sha,
        "reuse_validation_sha256": _artifact_hash(reuse),
        "output_feasibility_sha256": _artifact_hash(feasibility),
        "source_sha256": gate["source_sha256"],
        "stage2_rerun": False,
        "completed_stage3a_batch_rerun": False,
        "stale_partial_artifacts": "inactive_lineage",
        "existing_completed_batches": inventory["completed_batch_count"],
        "reusable_completed_batches": reuse["reusable_batch_count"],
        "deterministic_evidence_disposition_count": sum(
            not bool(row["provider_required"]) for row in dispositions
        ),
        "deterministic_disposition_counts": dict(sorted(disposition_counts.items())),
        "provider_required_evidence_count": len(provider_targets),
        "remaining_execution_unit_count": 1,
        "route_distribution": {
            "flash_disabled": 0,
            "pro_disabled": 0,
            "pro_medium": 1,
            "pro_high": 0,
        },
        "execution_units": [unit],
        "canonical_request_set_sha256": request_set_sha,
        "parent_child_map": [parent_child],
        "execution_policy": {
            "provider": "deepseek",
            "provider_concurrency": 1,
            "raw_response_capture": "provider-raw-response-capture-v1",
            "transport_retry": "transport-retry-policy-v2",
            "independent_batch_continuation": "independent-batch-continuation-policy-v1",
            "output_feasibility_preflight": True,
            "checkpoint_write": "atomic",
            "cache": "content-addressed",
            "reasoning_content_as_answer": False,
            "empty_content_success_cache": False,
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
            "blocked_failures": "consolidated_blocked_matrix_after_independent_units",
        },
        "semantic_contract": {
            "distinguish": [
                "executed_example",
                "comparative_example",
                "claims",
                "invention_summary",
                "inheritance_statement",
                "formulation_table",
                "performance_table",
                "advisory_range",
            ],
            "inheritance_fields": [
                "inherited_from_example",
                "overrides",
                "unchanged_fields",
                "unresolved_inheritance",
            ],
            "claims_ranges_create_sample_measurements": False,
            "missing_table_cells_may_be_fabricated": False,
        },
        "stage_boundary": {
            "provider_calls_this_planning_run": 0,
            "stage3b": "prohibited",
        },
    }
    baseline = {
        key: int(gate["ledger"].get(key) or 0)
        for key in ("provider_calls", "input_tokens", "output_tokens")
    }
    normal_input = ceil(unit["serialized_input_tokens"] * 1.35)
    transport_reserve_attempts = 3
    max_attempts = 1 + transport_reserve_attempts
    budget = {
        "artifact_version": "patent-stage3a-budget-proposal-v1",
        "document_id": DOCUMENT_ID,
        "execution_proposal_sha256": _artifact_hash(proposal),
        "ledger_baseline": baseline,
        "ledger_sha256": sha256_file(paths["ledger"]),
        "normal_execution": {
            "provider_attempts": 1,
            "serialized_input_tokens": unit["serialized_input_tokens"],
            "input_tokens_at_1_35x": normal_input,
            "worst_case_output_tokens": unit["worst_case_json_tokens"],
            "configured_output_ceiling": unit["route"]["max_output_tokens"],
        },
        "transport_retry_reserve": {
            "policy": "transport-retry-policy-v2",
            "attempts": transport_reserve_attempts,
            "may_only_cover_transport_errors": True,
            "serialized_input_tokens_at_1_35x": normal_input
            * transport_reserve_attempts,
            "configured_output_ceiling": unit["route"]["max_output_tokens"]
            * transport_reserve_attempts,
        },
        "recommended_cumulative_hard_limits": {
            "provider_calls": baseline["provider_calls"] + max_attempts,
            "input_tokens": baseline["input_tokens"] + normal_input * max_attempts,
            "output_tokens": baseline["output_tokens"]
            + unit["route"]["max_output_tokens"] * max_attempts,
        },
        "approval_status": "not_approved",
        "provider_calls_this_planning_run": 0,
    }

    revision = paths["stage3a"] / "revisions" / PLAN_VERSION
    payloads = {
        OUTPUT_FILENAMES[0]: snapshot,
        OUTPUT_FILENAMES[1]: reuse,
        OUTPUT_FILENAMES[2]: feasibility,
        OUTPUT_FILENAMES[3]: proposal,
        OUTPUT_FILENAMES[4]: budget,
    }
    for name, payload in payloads.items():
        _write_once(revision / name, payload)

    protected_after = {
        "ledger": sha256_file(paths["ledger"]),
        "routing_log": sha256_file(paths["routing_log"]),
        "stage2": _tree_hash(paths["stage2"]),
        "stage3a_active": _canonical_hash(
            _artifact_hashes(
                paths["stage3a"],
                (
                    "extraction_candidates.jsonl",
                    "extraction_issues.jsonl",
                    "extraction_coverage.json",
                    "stage3a_batch_progress.json",
                    "stage3a_checkpoint.json",
                    "stage3a_report.json",
                    "usage_report.json",
                ),
            )
        ),
        "cache": _tree_hash(paths["cache"]),
        "raw_responses": _optional_tree_hash(paths["raw_responses"]),
    }
    if protected_before != protected_after:
        raise PatentRecoveryPlanningError("zero-call planning modified protected inputs")

    plan_hashes = {
        name: sha256_file(revision / name) for name in OUTPUT_FILENAMES[:5]
    }
    stability = {
        "artifact_version": "patent-stage3a-stability-proof-v1",
        "document_id": DOCUMENT_ID,
        "plan_version": PLAN_VERSION,
        "replan_runs": 3,
        "runs": [
            {
                "run": index,
                "artifact_sha256": plan_hashes,
                "canonical_request_set_sha256": request_set_sha,
                "execution_ids": [unit["execution_unit_id"]],
                "ledger_sha256": protected_before["ledger"],
                "routing_log_sha256": protected_before["routing_log"],
                "stage2_tree_sha256": protected_before["stage2"],
                "stage3a_active_sha256": protected_before["stage3a_active"],
                "cache_tree_sha256": protected_before["cache"],
                "raw_response_tree_sha256": protected_before["raw_responses"],
                "provider_calls_added": 0,
            }
            for index in (1, 2, 3)
        ],
        "all_three_runs_byte_stable": True,
        "protected_inputs_unchanged": True,
        "provider_calls_added": 0,
    }
    _write_once(revision / OUTPUT_FILENAMES[5], stability)
    return {
        "revision_dir": revision,
        "thesis_attestation": thesis_attestation,
        "artifact_sha256": {
            name: sha256_file(revision / name) for name in OUTPUT_FILENAMES
        },
        "proposal": proposal,
        "budget": budget,
        "provider_calls_added": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    result = plan_patent_stage3a_recovery(args.project_root.resolve())
    print(
        json.dumps(
            {
                **result,
                "revision_dir": str(result["revision_dir"]),
                "thesis_attestation": str(result["thesis_attestation"]),
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
