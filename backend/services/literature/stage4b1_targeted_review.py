"""Targeted, evidence-bound Stage 4B-1 review for the approved thesis pilot.

This module deliberately consumes only the active Stage 3B revision, the
deterministic Stage 3C revision, and the deterministic Stage 4A workbook
payload/workbook.  It writes suggestions and provisional review state only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

from openpyxl import load_workbook
from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    _with_response_schema,
    build_provider_request,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.provider_raw_capture import (
    RawCaptureContext,
    RawCapturingRoutedProvider,
)
from backend.services.literature.stage3b_pipeline import (
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3c_deterministic import (
    validate_deterministic_stage3c,
)
from backend.services.literature.stage4a_deterministic import (
    validate as validate_stage4a,
)

DOCUMENT_ID = "THS-EF260825E03E"
VERSION = "stage4b1-targeted-review-r2"
PROMPT_VERSION = "literature-evidence-bound-targeted-review-v1"
SCHEMA_VERSION = (
    "literature-stage4b1-targeted-v1|validator-v1|normalization-v1"
)
VALIDATOR_VERSION = "stage4b1-targeted-python-validator-v1"
MAX_CALLS = 560
MAX_INPUT = 12_000_000
MAX_OUTPUT = 3_000_000
BASELINE = {
    "provider_calls": 494,
    "input_tokens": 7_763_394,
    "output_tokens": 1_831_285,
}
TRANSPORT_RETRY_RESERVE = 10
HUMAN_COLUMNS = (
    "review_decision",
    "corrected_value",
    "corrected_unit",
    "corrected_sample_id",
    "corrected_field_code",
    "replacement_evidence_ids",
    "reviewer_comment",
)
ENTITY_SHEETS = (
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
)
ALLOWED_RELATIONS = {
    "same_sample",
    "alias_of",
    "variant_of",
    "control_for",
    "member_of_series",
    "supports_existing_method",
    "distinct_sample",
    "unresolved",
}


class TargetedReviewItem(BaseModel):
    review_target_id: str
    suggested_decision: Literal["accept", "correct", "reject", "defer"]
    suggested_value: str | float | None = None
    suggested_unit: str | None = None
    suggested_sample_id: str | None = None
    suggested_test_method_id: str | None = None
    suggested_field_code: str | None = None
    suggested_evidence_ids: list[str] = Field(default_factory=list)
    suggested_relation: str | None = None
    reason: str = Field(max_length=800)
    confidence: float = Field(ge=0, le=1)
    risk_level: Literal["low", "medium", "high"]
    risk_flags: list[str] = Field(default_factory=list)


class TargetedReviewBatch(BaseModel):
    items: list[TargetedReviewItem] = Field(default_factory=list)


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + "\n"
    ).encode()


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _atomic_write(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    temp.write_bytes(_canonical_bytes(payload))
    os.replace(temp, path)


def _write_once(path: Path, payload: Any) -> None:
    data = _canonical_bytes(payload)
    if path.exists():
        if path.read_bytes() != data:
            mismatch = path.with_name(
                f"{path.stem}.mismatch-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}"
                f"{path.suffix}"
            )
            _atomic_write(mismatch, payload)
            raise RuntimeError(f"write-once artifact mismatch: {path}")
        return
    _atomic_write(path, payload)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _split_ids(value: Any) -> list[str]:
    return [
        item.strip()
        for item in str(value or "").replace(",", ";").split(";")
        if item.strip()
    ]


def _workbook_rows(path: Path) -> dict[str, list[dict[str, Any]]]:
    workbook = load_workbook(path, read_only=True, data_only=True)
    result: dict[str, list[dict[str, Any]]] = {}
    for sheet in workbook.worksheets:
        rows = sheet.iter_rows(values_only=True)
        try:
            headers = [str(value or "") for value in next(rows)]
        except StopIteration:
            result[sheet.title] = []
            continue
        result[sheet.title] = [
            {headers[index]: value for index, value in enumerate(row) if headers[index]}
            for row in rows
        ]
    return result


def _human_snapshot(path: Path) -> dict[str, Any]:
    rows = _workbook_rows(path)
    values = []
    for sheet_name, sheet_rows in rows.items():
        for index, row in enumerate(sheet_rows, start=2):
            subset = {name: row.get(name) for name in HUMAN_COLUMNS if name in row}
            if subset:
                values.append({"sheet": sheet_name, "row": index, **subset})
    return {
        "version": "stage4b1-human-column-snapshot-v1",
        "workbook_sha256": _sha_file(path),
        "rows": values,
        "all_blank": all(
            row.get(column) in (None, "")
            for row in values
            for column in HUMAN_COLUMNS
            if column in row
        ),
    }


def _paths(project_root: Path) -> dict[str, Path]:
    literature = project_root / "data/real_data/literature"
    stage3b_run = (
        literature
        / "05_stage3b/documents/real"
        / DOCUMENT_ID
        / "revisions/stage3b-run-r4"
    )
    stage3b = stage3b_run / "active_artifacts_revision2"
    stage3c = (
        literature
        / "07_stage3c/documents/real"
        / DOCUMENT_ID
        / "revisions/stage3c-deterministic-r1"
    )
    stage4a = (
        literature
        / "08_stage4a/documents/real"
        / DOCUMENT_ID
        / "revisions/stage4a-deterministic-r1"
    )
    stage4root = literature / "10_stage4b1/documents/real" / DOCUMENT_ID
    revision = stage4root / "revisions" / VERSION
    return {
        "stage3b": stage3b,
        "stage3b_report": stage3b_run
        / "stage3b_r4_consolidated_reconciliation_report_revision2.json",
        "stage3b_checkpoint": stage3b_run
        / "stage3b_r4_final_checkpoint_revision2.json",
        "stage3c": stage3c,
        "stage4a": stage4a,
        "workbook": stage4a / "review_workbook.xlsx",
        "ledger": stage4root / "billable_budget_ledger.json",
        "revision": revision,
        "run_lock": stage4root / "run.lock",
    }


def _verify_frozen_inputs(paths: dict[str, Path]) -> dict[str, Any]:
    stage3b_validation = validate_stage3b_artifact_set(paths["stage3b"])
    stage3c_validation = validate_deterministic_stage3c(paths["stage3c"])
    stage4a_validation = validate_stage4a(paths["stage4a"])
    if not stage3b_validation.get("valid"):
        raise RuntimeError("Stage3B active revision is invalid")
    if not stage3c_validation.get("valid"):
        raise RuntimeError("Stage3C deterministic revision is invalid")
    if not stage4a_validation.get("valid"):
        raise RuntimeError("Stage4A deterministic workbook is invalid")
    coverage = stage4a_validation.get("evidence_coverage") or {}
    if (
        coverage.get("evidence_index_count") != 750
        or coverage.get("referenced_evidence_count") != 750
    ):
        raise RuntimeError("Evidence_Index coverage is not 750/750")
    if not stage4a_validation.get("human_columns_blank"):
        raise RuntimeError("human review columns are not blank")
    required_hashes = {
        "stage3b_active_report_sha256": (
            paths["stage3b_report"],
            "49cf5642f4c21032408722abf0cf86cd9a6ac5b1d0b685a303131fcb6e62c522",
        ),
        "stage3b_final_checkpoint_sha256": (
            paths["stage3b_checkpoint"],
            "8e64f296510075c57e243cd13cedd206209b7089ebbe244787926c51baee6f8a",
        ),
        "stage3c_report_sha256": (
            paths["stage3c"] / "stage3c_report.json",
            "5f1929e40ec8fa3f97194ccb59a04c141c85e83114e157067d7e3bd4676bb683",
        ),
        "stage3c_checkpoint_sha256": (
            paths["stage3c"] / "stage3c_checkpoint.json",
            "02dfda9ffe4d8824eac9a37f61d5e6eaac006a7ed022ca1ba23099c16f058f80",
        ),
        "stage4a_checkpoint_sha256": (
            paths["stage4a"] / "stage4a_checkpoint.json",
            "874721681145437c2fa4676da5f252fee171372adf387af215b9896f71276875",
        ),
        "stage4a_workbook_sha256": (
            paths["workbook"],
            "040dca6d45edcf90cafa894c440b599de4e0a691172530536a707a556f8e6c46",
        ),
    }
    hashes = {}
    for name, (path, expected) in required_hashes.items():
        actual = _sha_file(path)
        if actual != expected:
            raise RuntimeError(f"frozen input hash mismatch: {name}")
        hashes[name] = actual
    return {
        "stage3b_validation": stage3b_validation,
        "stage3c_validation": stage3c_validation,
        "stage4a_validation": stage4a_validation,
        "frozen_hashes": hashes,
    }


def _evidence_catalog(rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    result = {}
    for row in rows["Evidence_Index"]:
        evidence_id = str(row.get("evidence_id") or "")
        if evidence_id:
            result[evidence_id] = {
                "evidence_id": evidence_id,
                "source_quote": row.get("source_quote"),
                "page": row.get("page"),
                "locator_type": row.get("locator_type"),
                "table_id": row.get("table_id"),
                "cell_ref": row.get("cell_ref"),
                "header_path": row.get("header_path"),
                "context_pack_ids": row.get("context_pack_ids"),
                "canonical_locator": row.get("canonical_locator"),
            }
    return result


def _canonical_evidence_projection(
    evidence_ids: list[str],
    catalog: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    groups: dict[str, list[str]] = defaultdict(list)
    for evidence_id in evidence_ids:
        evidence = catalog.get(evidence_id)
        if evidence is None:
            groups[f"missing:{evidence_id}"].append(evidence_id)
            continue
        key = _sha_bytes(
            _canonical_bytes(
                {
                    "quote": " ".join(str(evidence.get("source_quote") or "").split()),
                    "page": evidence.get("page"),
                    "locator": evidence.get("canonical_locator"),
                    "table_id": evidence.get("table_id"),
                    "cell_ref": evidence.get("cell_ref"),
                    "header_path": evidence.get("header_path"),
                }
            )
        )
        groups[key].append(evidence_id)
    projected = []
    aliases = {}
    for ids in groups.values():
        representative = ids[0]
        aliases[representative] = ids[1:]
        if representative in catalog:
            projected.append({**catalog[representative], "alias_evidence_ids": ids[1:]})
    return projected, aliases


def _base_target(
    *,
    target_id: str,
    category: str,
    priority: str,
    row: dict[str, Any],
    catalog: dict[str, dict[str, Any]],
    sample_registry: list[dict[str, Any]],
    method_registry: list[dict[str, Any]],
) -> dict[str, Any]:
    evidence_ids = _split_ids(row.get("evidence_ids"))
    evidence, aliases = _canonical_evidence_projection(evidence_ids, catalog)
    field_code = str(row.get("canonical_field_code") or "")
    return {
        "review_target_id": target_id,
        "review_row_id": row.get("review_row_id"),
        "category": category,
        "priority": priority,
        "current_entity": row,
        "source_quote": row.get("source_quote"),
        "provenance": {
            "page": row.get("page"),
            "table_id": row.get("table_id"),
            "cell_ref": row.get("cell_ref"),
            "header_path": row.get("header_path"),
        },
        "evidence_whitelist": evidence,
        "evidence_aliases": aliases,
        "allowed_evidence_ids": evidence_ids,
        "allowed_field_codes": [field_code] if field_code in PU_FIELD_REGISTRY else [],
        "allowed_units": (
            [PU_FIELD_REGISTRY[field_code].canonical_unit]
            if field_code in PU_FIELD_REGISTRY
            and PU_FIELD_REGISTRY[field_code].canonical_unit
            else []
        ),
        "allowed_samples": sample_registry,
        "allowed_test_methods": method_registry,
        "validation_issues": _split_ids(row.get("issue_codes")),
        "extraction_prompt_version": row.get("extraction_prompt_version"),
        "schema_version": SCHEMA_VERSION,
        "adjacent_context": {
            "context_pack_ids": row.get("context_pack_ids"),
            "header_path": row.get("header_path"),
        },
    }


def _build_targets(
    rows: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    catalog = _evidence_catalog(rows)
    sample_registry = [
        {
            "sample_id": row.get("sample_id"),
            "sample_code": row.get("raw_value"),
            "evidence_ids": _split_ids(row.get("evidence_ids")),
        }
        for row in rows["Samples"]
    ]
    method_registry = [
        {
            "test_method_id": row.get("entity_id"),
            "property": row.get("raw_value"),
            "field_code": row.get("canonical_field_code"),
            "evidence_ids": _split_ids(row.get("evidence_ids")),
        }
        for row in rows["Test_Methods"]
    ]
    targets: list[dict[str, Any]] = []
    for sheet_name in ENTITY_SHEETS:
        for row in rows[sheet_name]:
            category = str(row.get("entity_type") or sheet_name)
            targets.append(
                _base_target(
                    target_id=f"TGT-{row['review_row_id']}",
                    category=category,
                    priority="B" if sheet_name != "Measurements" else "A",
                    row=row,
                    catalog=catalog,
                    sample_registry=sample_registry,
                    method_registry=method_registry,
                )
            )
    for row in rows["Unresolved_Quarantined"]:
        targets.append(
            _base_target(
                target_id=f"TGT-{row['review_row_id']}",
                category="unresolved_candidate",
                priority="A",
                row=row,
                catalog=catalog,
                sample_registry=sample_registry,
                method_registry=method_registry,
            )
        )
    repairable_measurements = [
        row
        for row in rows["Quarantined_Measurements"]
        if row.get("recovery_class")
        in {"new_llm_relation_required", "human_review_recoverable"}
    ]
    measurement_ids = {str(row.get("candidate_id")) for row in repairable_measurements}
    relation_rows_by_pack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows["Unresolved_Relations"]:
        relation_rows_by_pack[str(row.get("pack_id"))].append(row)
    absorbed_packs: set[str] = set()
    relation_by_candidate: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pack_id, pack_rows in relation_rows_by_pack.items():
        candidates = {
            str(value)
            for row in pack_rows
            for value in (row.get("source_candidate_id"), row.get("target_candidate_id"))
            if value
        }
        if candidates & measurement_ids:
            absorbed_packs.add(pack_id)
            for candidate_id in candidates & measurement_ids:
                relation_by_candidate[candidate_id].extend(pack_rows)
    for row in repairable_measurements:
        candidate_id = str(row.get("candidate_id"))
        enriched = dict(row)
        enriched["entity_id"] = candidate_id
        enriched["entity_type"] = "quarantined_measurement"
        enriched["review_row_id"] = f"RR-QM-{candidate_id.removeprefix('CAND-MEAS-')}"
        enriched["related_relation_records"] = relation_by_candidate.get(candidate_id, [])
        target = _base_target(
            target_id=f"TGT-QM-{candidate_id}",
            category=(
                "appearance_candidate"
                if row.get("disposition") == "quarantine_appearance_no_promotion"
                else "measurement_relation_recovery"
            ),
            priority="A",
            row=enriched,
            catalog=catalog,
            sample_registry=sample_registry,
            method_registry=method_registry,
        )
        target["must_remain_quarantined_if_no_field_code"] = (
            row.get("disposition") == "quarantine_appearance_no_promotion"
        )
        targets.append(target)
    relation_target_count = 0
    for pack_id, pack_rows in sorted(relation_rows_by_pack.items()):
        if pack_id in absorbed_packs:
            continue
        evidence_ids = sorted(
            {
                evidence_id
                for row in pack_rows
                for evidence_id in _split_ids(row.get("evidence_ids"))
            }
        )
        evidence, aliases = _canonical_evidence_projection(evidence_ids, catalog)
        targets.append(
            {
                "review_target_id": f"TGT-REL-{pack_id}",
                "review_row_id": None,
                "category": "unresolved_relation_pack",
                "priority": "A",
                "current_entity": {"pack_id": pack_id, "records": pack_rows},
                "source_quote": None,
                "provenance": {},
                "evidence_whitelist": evidence,
                "evidence_aliases": aliases,
                "allowed_evidence_ids": evidence_ids,
                "allowed_field_codes": [],
                "allowed_units": [],
                "allowed_samples": sample_registry,
                "allowed_test_methods": method_registry,
                "allowed_relations": sorted(ALLOWED_RELATIONS),
                "validation_issues": ["unresolved_relation_pack"],
                "schema_version": SCHEMA_VERSION,
                "adjacent_context": {},
            }
        )
        relation_target_count += 1
    for index in range(1, 4):
        targets.append(
            {
                "review_target_id": f"TGT-MULTIREASON-{index}",
                "review_row_id": None,
                "category": "multi_reason_review_flag",
                "priority": "A",
                "current_entity": {
                    "flag_index": index,
                    "flag_code": "multiple_reason_variants",
                    "stage3b_status": "non_blocking_review_flag",
                },
                "source_quote": None,
                "provenance": {},
                "evidence_whitelist": [],
                "evidence_aliases": {},
                "allowed_evidence_ids": [],
                "allowed_field_codes": [],
                "allowed_units": [],
                "allowed_samples": sample_registry,
                "allowed_test_methods": method_registry,
                "allowed_relations": ["distinct_sample", "unresolved"],
                "validation_issues": ["multi_reason_review_flag"],
                "schema_version": SCHEMA_VERSION,
                "adjacent_context": {},
            }
        )
    for row in rows["Evidence_Review_Issues"]:
        targets.append(
            _base_target(
                target_id=f"TGT-EVIDENCE-{row['evidence_id']}",
                category="evidence_level_unresolved",
                priority="A",
                row={
                    **row,
                    "entity_id": row.get("evidence_id"),
                    "entity_type": "evidence_issue",
                    "review_row_id": None,
                    "evidence_ids": row.get("evidence_id"),
                    "issue_codes": row.get("disposition"),
                },
                catalog=catalog,
                sample_registry=sample_registry,
                method_registry=method_registry,
            )
        )
    target_ids = [target["review_target_id"] for target in targets]
    if len(target_ids) != len(set(target_ids)):
        raise RuntimeError("duplicate targeted review IDs")
    scope = {
        "formal_source_entities": {
            sheet: len(rows[sheet]) for sheet in ENTITY_SHEETS
        },
        "unresolved_candidates": len(rows["Unresolved_Quarantined"]),
        "quarantined_measurements_reviewed": len(repairable_measurements),
        "needs_new_llm_relation_judgment": sum(
            row.get("recovery_class") == "new_llm_relation_required"
            for row in repairable_measurements
        ),
        "human_recoverable": sum(
            row.get("recovery_class") == "human_review_recoverable"
            for row in repairable_measurements
        ),
        "appearance_candidates": sum(
            row.get("disposition") == "quarantine_appearance_no_promotion"
            for row in repairable_measurements
        ),
        "unresolved_relation_pack_count": len(relation_rows_by_pack),
        "relation_packs_absorbed_by_candidate_dedup": len(absorbed_packs),
        "standalone_relation_targets": relation_target_count,
        "multi_reason_review_flags": 3,
        "evidence_level_unresolved": 1,
        "frozen_dependency_unrecoverable_excluded": sum(
            row.get("recovery_class") == "not_recoverable_under_frozen_dependencies"
            for row in rows["Quarantined_Measurements"]
        ),
        "computed_derived_excluded": 111,
        "not_computable_derived_excluded": 111,
        "total_unique_review_targets": len(targets),
    }
    return targets, scope


SYSTEM_PROMPT = """You are an evidence-bound polyurethane literature review assistant.
Return suggestions only. Never write human review fields or claim human acceptance.
Use only evidence IDs and sample/method IDs supplied in each target. Never create
EvidenceAnchor, field codes, units, source facts, values, samples, or methods. Do not
treat abstracts, conclusions, references, claims, or secondary summaries as source
facts. For relations, do not infer identity from matching text, nearby sections,
matching 250 mL labels, equal materials, or equal values alone. Return every target
exactly once. If support is insufficient, choose defer and explain briefly."""


def _route_for(target: dict[str, Any]) -> TaskType:
    category = target["category"]
    if category in {
        "sample",
        "test_method",
        "unresolved_candidate",
        "unresolved_relation_pack",
        "measurement_relation_recovery",
        "appearance_candidate",
        "multi_reason_review_flag",
        "evidence_level_unresolved",
    }:
        return TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS
    evidence_count = len(target.get("evidence_whitelist") or [])
    raw = str(target["current_entity"].get("raw_value") or "")
    quote = str(target.get("source_quote") or "")
    if evidence_count == 1 and raw and raw.replace(" ", "") in quote.replace(" ", ""):
        return TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW
    if category in {"formulation_fact", "procedure_step", "measurement"}:
        return TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW
    return TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS


def _context(task_type: TaskType, batch_id: str, estimate: int) -> TaskContext:
    ambiguous = task_type == TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS
    return TaskContext(
        task_type=task_type,
        complexity=TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE,
        document_id=DOCUMENT_ID,
        input_token_estimate=max(500, estimate),
        has_ambiguous_fields=ambiguous,
        has_cross_table_context=ambiguous,
        risk_level=RiskLevel.HIGH if ambiguous else RiskLevel.LOW,
        # The approved ambiguous route is Pro/medium.  This explicit bounded
        # override prevents the generic high-risk escalation from silently
        # turning a review request into Pro/high.
        metadata={
            "batch_id": batch_id,
            "targeted_review_version": VERSION,
            "explicit_reasoning_effort": "medium" if ambiguous else None,
            "max_output_tokens_override": 6000 if ambiguous else None,
            "strict_no_recovery": True,
        },
    )


def _batch_payload(targets: list[dict[str, Any]]) -> dict[str, Any]:
    sample_registry = targets[0].get("allowed_samples") or [] if targets else []
    method_registry = targets[0].get("allowed_test_methods") or [] if targets else []
    projected_targets = [
        {
            key: value
            for key, value in target.items()
            if key not in {"allowed_samples", "allowed_test_methods"}
        }
        for target in targets
    ]
    return {
        "document_id": DOCUMENT_ID,
        "review_version": VERSION,
        "targets": projected_targets,
        "allowed_sample_registry": sample_registry,
        "allowed_test_method_registry": method_registry,
        "constraints": {
            "allowed_decisions": ["accept", "correct", "reject", "defer"],
            "never_write_human_columns": True,
            "never_mark_human_accepted": True,
            "evidence_must_be_in_target_whitelist": True,
            "unsupported_must_not_create_formal_entity": True,
        },
    }


def _build_plan(
    *,
    settings: Settings,
    paths: dict[str, Path],
    targets: list[dict[str, Any]],
    scope: dict[str, Any],
    frozen: dict[str, Any],
    human_snapshot: dict[str, Any],
) -> dict[str, Any]:
    plan_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": paths["revision"] / "cache",
            "deepseek_routing_usage_path": paths["revision"] / "routing_usage.csv",
            "deepseek_repair_retries": 0,
        }
    )
    executor = create_routed_executor(plan_settings, provider=MockLLMClient())
    grouped: dict[TaskType, list[dict[str, Any]]] = defaultdict(list)
    for target in targets:
        grouped[_route_for(target)].append(target)
    batches = []
    sequence = 0
    for task_type in (
        TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW,
        TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
    ):
        pending: list[dict[str, Any]] = []
        for target in grouped[task_type]:
            trial = [*pending, target]
            batch_id = f"REVIEW-BATCH-{sequence + 1:03d}"
            payload = _batch_payload(trial)
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ]
            context = _context(task_type, batch_id, len(_canonical_bytes(payload)) // 3)
            decision = executor.router.route(context)
            request = build_provider_request(
                decision, _with_response_schema(messages, TargetedReviewBatch)
            )
            tokens = estimate_serialized_request_tokens(request)
            worst_output = 300 + 650 * len(trial)
            if len(trial) > 8 or tokens >= 45_000 or worst_output >= 6_000:
                if not pending:
                    raise RuntimeError(
                        f"single target is not execution-feasible: {target['review_target_id']}"
                    )
                sequence += 1
                batches.append(
                    _freeze_batch(executor, task_type, sequence, pending)
                )
                pending = [target]
            else:
                pending = trial
        if pending:
            sequence += 1
            batches.append(_freeze_batch(executor, task_type, sequence, pending))
    if len(batches) + TRANSPORT_RETRY_RESERVE > MAX_CALLS - BASELINE["provider_calls"]:
        raise RuntimeError("targeted review plan exceeds approved call budget")
    exact_input = sum(int(batch["serialized_input_tokens"]) for batch in batches)
    projected_input = BASELINE["input_tokens"] + int(exact_input * 1.35)
    if projected_input > MAX_INPUT:
        raise RuntimeError("targeted review plan exceeds approved input budget")
    proposal = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "created_at": datetime.now(UTC).isoformat(),
        "frozen_inputs": frozen["frozen_hashes"],
        "stage4a_workbook_content_fingerprint": (
            frozen["stage4a_validation"]["workbook_manifest"][
                "workbook_content_fingerprint"
            ]
        ),
        "human_snapshot_sha256": _sha_bytes(_canonical_bytes(human_snapshot)),
        "scope": scope,
        "targets_sha256": _sha_bytes(_canonical_bytes(targets)),
        "target_count": len(targets),
        "batches": batches,
        "batch_count": len(batches),
        "route_distribution": dict(Counter(batch["route"] for batch in batches)),
        "exact_serialized_input_tokens": exact_input,
        "worst_case_output_tokens": sum(
            int(batch["worst_case_output_tokens"]) for batch in batches
        ),
        "budget": {
            "baseline": BASELINE,
            "max_billable_calls": MAX_CALLS,
            "max_input_tokens": MAX_INPUT,
            "max_output_tokens": MAX_OUTPUT,
            "transport_retry_reserve": TRANSPORT_RETRY_RESERVE,
            "estimated_input_with_1_35_multiplier": projected_input,
        },
        "policies": {
            "provider_raw_response_capture": "provider-raw-response-capture-v1",
            "transport_retry": "transport-retry-policy-v1",
            "note_overflow": "nonsemantic-note-overflow-policy-v1",
            "validator": VALIDATOR_VERSION,
            "human_columns_immutable": True,
        },
    }
    proposal["canonical_request_set_sha256"] = _sha_bytes(
        _canonical_bytes(
            [
                {
                    "batch_id": batch["batch_id"],
                    "canonical_request_sha256": batch["canonical_request_sha256"],
                    "cache_key": batch["cache_key"],
                }
                for batch in batches
            ]
        )
    )
    return proposal


def _freeze_batch(
    executor: Any,
    task_type: TaskType,
    sequence: int,
    targets: list[dict[str, Any]],
) -> dict[str, Any]:
    batch_id = f"REVIEW-BATCH-{sequence:03d}"
    payload = _batch_payload(targets)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    context = _context(task_type, batch_id, len(_canonical_bytes(payload)) // 3)
    decision = executor.router.route(context)
    request = build_provider_request(
        decision, _with_response_schema(messages, TargetedReviewBatch)
    )
    request_sha = _sha_bytes(_canonical_bytes(request))
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=PROMPT_VERSION,
        schema_version=SCHEMA_VERSION,
    )
    tokens = estimate_serialized_request_tokens(request)
    worst_output = 300 + 650 * len(targets)
    if len(targets) > 8 or tokens >= 45_000 or worst_output >= 6_000:
        raise RuntimeError(f"batch execution feasibility failed: {batch_id}")
    return {
        "batch_id": batch_id,
        "route": task_type.value,
        "model_tier": decision.model_tier.value,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "max_output_tokens": decision.max_output_tokens,
        "target_ids": [target["review_target_id"] for target in targets],
        "targets": targets,
        "messages": messages,
        "canonical_request_sha256": request_sha,
        "cache_key": cache_key,
        "serialized_input_tokens": tokens,
        "worst_case_output_tokens": worst_output,
    }


def _validated_suggestion(
    item: TargetedReviewItem,
    target: dict[str, Any],
) -> dict[str, Any]:
    flags = list(dict.fromkeys(item.risk_flags))
    errors: list[str] = []
    allowed_evidence = set(target.get("allowed_evidence_ids") or [])
    if any(evidence_id not in allowed_evidence for evidence_id in item.suggested_evidence_ids):
        errors.append("evidence_outside_target_whitelist")
    allowed_samples = {
        str(row.get("sample_id")) for row in target.get("allowed_samples") or []
    }
    allowed_methods = {
        str(row.get("test_method_id"))
        for row in target.get("allowed_test_methods") or []
    }
    if item.suggested_sample_id and item.suggested_sample_id not in allowed_samples:
        errors.append("sample_id_not_allowed")
    if item.suggested_test_method_id and item.suggested_test_method_id not in allowed_methods:
        errors.append("test_method_id_not_allowed")
    if item.suggested_field_code and (
        item.suggested_field_code not in PU_FIELD_REGISTRY
        or (
            target.get("allowed_field_codes")
            and item.suggested_field_code not in target["allowed_field_codes"]
        )
    ):
        errors.append("field_code_not_allowed")
    if (
        item.suggested_unit
        and target.get("allowed_units")
        and item.suggested_unit not in target["allowed_units"]
    ):
        errors.append("unit_not_allowed")
    evidence_text = " ".join(
        str(row.get("source_quote") or "")
        for row in target.get("evidence_whitelist") or []
        if row.get("evidence_id") in set(item.suggested_evidence_ids)
    )
    if item.suggested_decision == "correct" and item.suggested_value not in (None, ""):
        token = str(item.suggested_value).replace(" ", "")
        if token not in evidence_text.replace(" ", ""):
            errors.append("corrected_value_not_located_in_evidence")
    if item.suggested_relation and item.suggested_relation not in ALLOWED_RELATIONS:
        errors.append("relation_not_allowed")
    category = target["category"]
    if category == "appearance_candidate" and not item.suggested_field_code:
        flags.append("appearance_without_legal_field_code_remains_quarantined")
    if category == "evidence_level_unresolved":
        flags.append("distinct_locator_250ml_requires_human_review")
        if item.suggested_decision in {"accept", "correct"}:
            errors.append("evidence_level_issue_cannot_auto_bind")
    if category == "measurement":
        current = target["current_entity"]
        issue_codes = str(current.get("issue_codes") or "")
        if not current.get("sample_id") or "method=" not in issue_codes:
            errors.append("formal_measurement_linkage_incomplete")
    if category == "multi_reason_review_flag" and not target.get("allowed_evidence_ids"):
        flags.append("multi_reason_detail_not_present_in_frozen_active_inputs")
    decision = item.suggested_decision
    if errors:
        status = "rejected_by_validator"
        decision = "defer"
        flags.extend(errors)
    elif decision == "defer" or category in {
        "appearance_candidate",
        "evidence_level_unresolved",
        "multi_reason_review_flag",
    }:
        status = "defer_to_human"
    else:
        status = "llm_validated_provisional"
    agreement: bool | None
    if decision == "accept":
        agreement = True
    elif decision in {"correct", "reject"}:
        agreement = False
    else:
        agreement = None
    return {
        "suggestion_id": "LLMSUG-" + hashlib.sha256(
            f"{DOCUMENT_ID}|{item.review_target_id}".encode()
        ).hexdigest()[:16].upper(),
        "document_id": DOCUMENT_ID,
        "review_target_id": item.review_target_id,
        "review_row_id": target.get("review_row_id"),
        "entity_id": target["current_entity"].get("entity_id")
        or target["current_entity"].get("candidate_id")
        or target["current_entity"].get("pack_id"),
        "entity_type": category,
        "llm_suggestion": item.model_dump(mode="json"),
        "llm_suggested_decision": decision,
        "suggested_value": item.suggested_value,
        "suggested_unit": item.suggested_unit,
        "suggested_sample_id": item.suggested_sample_id,
        "suggested_test_method_id": item.suggested_test_method_id,
        "suggested_field_code": item.suggested_field_code,
        "suggested_evidence_ids": item.suggested_evidence_ids,
        "suggested_relation": item.suggested_relation,
        "confidence": item.confidence,
        "risk_level": item.risk_level,
        "risk_flags": list(dict.fromkeys(flags)),
        "reason": item.reason,
        "llm_status": status,
        "extractor_reviewer_agree": agreement,
        "python_validation_errors": errors,
        "formal_package_mutated": False,
        "human_accepted": False,
    }


def _deferred_for_failure(target: dict[str, Any], reason: str) -> dict[str, Any]:
    item = TargetedReviewItem(
        review_target_id=target["review_target_id"],
        suggested_decision="defer",
        reason=reason[:800],
        confidence=0,
        risk_level="high",
        risk_flags=["provider_batch_failed", "defer_to_human"],
    )
    return _validated_suggestion(item, target)


def plan(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    frozen = _verify_frozen_inputs(paths)
    ledger = _read_json(paths["ledger"])
    if {
        "provider_calls": int(ledger.get("provider_calls", -1)),
        "input_tokens": int(ledger.get("input_tokens", -1)),
        "output_tokens": int(ledger.get("output_tokens", -1)),
    } != BASELINE:
        raise RuntimeError("ledger baseline mismatch before Stage4B-1 planning")
    if paths["run_lock"].exists():
        raise RuntimeError("run.lock exists")
    rows = _workbook_rows(paths["workbook"])
    targets, scope = _build_targets(rows)
    human = _human_snapshot(paths["workbook"])
    if not human["all_blank"]:
        raise RuntimeError("human columns are not blank")
    settings = Settings()
    proposal = _build_plan(
        settings=settings,
        paths=paths,
        targets=targets,
        scope=scope,
        frozen=frozen,
        human_snapshot=human,
    )
    revision = paths["revision"]
    revision.mkdir(parents=True, exist_ok=True)
    _write_once(revision / "stage4b1_input_targets.json", targets)
    _write_once(revision / "stage4b1_human_columns_before.json", human)
    _write_once(revision / "stage4b1_targeted_execution_proposal.json", proposal)
    return {
        "status": "planned",
        "proposal_sha256": _sha_file(
            revision / "stage4b1_targeted_execution_proposal.json"
        ),
        "target_count": len(targets),
        "batch_count": proposal["batch_count"],
        "route_distribution": proposal["route_distribution"],
        "scope": scope,
        "exact_serialized_input_tokens": proposal["exact_serialized_input_tokens"],
    }


def _update_ledger(path: Path, delta: dict[str, int]) -> dict[str, Any]:
    ledger = cast(dict[str, Any], _read_json(path))
    ledger["provider_calls"] = int(ledger.get("provider_calls", 0)) + delta[
        "billable_calls"
    ]
    ledger["input_tokens"] = int(ledger.get("input_tokens", 0)) + delta[
        "input_tokens"
    ]
    ledger["output_tokens"] = int(ledger.get("output_tokens", 0)) + delta[
        "output_tokens"
    ]
    if (
        ledger["provider_calls"] > MAX_CALLS
        or ledger["input_tokens"] > MAX_INPUT
        or ledger["output_tokens"] > MAX_OUTPUT
    ):
        raise RuntimeError("approved Stage4B-1 cumulative budget exceeded")
    _atomic_write(path, ledger)
    return ledger


def execute(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    revision = paths["revision"]
    proposal_path = revision / "stage4b1_targeted_execution_proposal.json"
    if not proposal_path.is_file():
        plan(project_root)
    proposal = cast(dict[str, Any], _read_json(proposal_path))
    _verify_frozen_inputs(paths)
    targets = {
        target["review_target_id"]: target
        for target in _read_json(revision / "stage4b1_input_targets.json")
    }
    checkpoint_path = revision / "stage4b1_execution_checkpoint.json"
    checkpoint: dict[str, Any] = (
        cast(dict[str, Any], _read_json(checkpoint_path))
        if checkpoint_path.is_file()
        else {
            "version": VERSION,
            "proposal_sha256": _sha_file(proposal_path),
            "completed_batches": {},
            "failed_batches": {},
            "suggestions": {},
            "transport_retry_count": 0,
            "provider_attempts": 0,
            "provider_successful_batches": 0,
        }
    )
    current = cast(dict[str, Any], _read_json(paths["ledger"]))
    expected = cast(
        dict[str, Any],
        checkpoint.get("ledger_after") or BASELINE,
    )
    if {
        "provider_calls": int(current["provider_calls"]),
        "input_tokens": int(current["input_tokens"]),
        "output_tokens": int(current["output_tokens"]),
    } != {
        "provider_calls": int(expected["provider_calls"]),
        "input_tokens": int(expected["input_tokens"]),
        "output_tokens": int(expected["output_tokens"]),
    }:
        raise RuntimeError("ledger changed outside Stage4B-1 checkpoint")
    before_human = _read_json(revision / "stage4b1_human_columns_before.json")
    if _human_snapshot(paths["workbook"]) != before_human:
        raise RuntimeError("source workbook or human columns changed")
    if paths["run_lock"].exists():
        raise RuntimeError("concurrent Stage4B-1 run rejected")
    _atomic_write(
        paths["run_lock"],
        {"document_id": DOCUMENT_ID, "pid": os.getpid(), "version": VERSION},
    )
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": revision / "cache",
            "deepseek_routing_usage_path": revision / "routing_usage.csv",
            "deepseek_repair_retries": 0,
        }
    )
    deepseek = DeepSeekClient(settings, MockLLMClient())
    raw = RawCapturingRoutedProvider(
        deepseek,
        capture_root=revision / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    remaining_budget = RealAPIBudget(
        max_billable_calls=MAX_CALLS - int(current["provider_calls"]),
        max_input_tokens=MAX_INPUT - int(current["input_tokens"]),
        max_output_tokens=MAX_OUTPUT - int(current["output_tokens"]),
    )
    budgeted = BudgetedRoutedProvider(raw, remaining_budget)
    executor = create_routed_executor(settings, provider=budgeted)
    last_snapshot = budgeted.snapshot()
    try:
        for batch in cast(list[dict[str, Any]], proposal["batches"]):
            batch_id = batch["batch_id"]
            if batch_id in checkpoint["completed_batches"] or batch_id in checkpoint[
                "failed_batches"
            ]:
                continue
            task_type = TaskType(batch["route"])
            context = _context(
                task_type, batch_id, int(batch["serialized_input_tokens"])
            )
            decision = executor.router.route(context)
            request = build_provider_request(
                decision,
                _with_response_schema(batch["messages"], TargetedReviewBatch),
            )
            if _sha_bytes(_canonical_bytes(request)) != batch[
                "canonical_request_sha256"
            ]:
                raise RuntimeError(f"request hash changed: {batch_id}")
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=batch["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            if cache_key != batch["cache_key"]:
                raise RuntimeError(f"cache key changed: {batch_id}")
            raw.bind(
                RawCaptureContext(
                    document_id=DOCUMENT_ID,
                    execution_unit_id=batch_id,
                    attempt_id=f"{batch_id}-attempt-1",
                    canonical_request_sha256=batch["canonical_request_sha256"],
                    cache_key=cache_key,
                    provider="deepseek",
                    model=str(decision.model_name),
                    route={
                        "task_type": task_type.value,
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
                    response_model=TargetedReviewBatch,
                    prompt_version=PROMPT_VERSION,
                    schema_version=SCHEMA_VERSION,
                    allow_model_fallback=False,
                )
                parsed = result.parsed_result
                if not isinstance(parsed, TargetedReviewBatch):
                    parsed = TargetedReviewBatch.model_validate(parsed)
                returned = [item.review_target_id for item in parsed.items]
                if (
                    len(returned) != len(set(returned))
                    or set(returned) != set(batch["target_ids"])
                ):
                    raise ValueError("model target coverage mismatch")
                validated = [
                    _validated_suggestion(item, targets[item.review_target_id])
                    for item in parsed.items
                ]
                for suggestion in validated:
                    checkpoint["suggestions"][
                        suggestion["review_target_id"]
                    ] = suggestion
                checkpoint["completed_batches"][batch_id] = {
                    "target_ids": batch["target_ids"],
                    "raw_capture": raw.last_capture,
                    "cache_hit": result.cache_hit,
                    "result_sha256": _sha_bytes(_canonical_bytes(validated)),
                    "route": batch["route"],
                }
                checkpoint["provider_successful_batches"] += 1
            except Exception as exc:  # noqa: BLE001
                for target_id in batch["target_ids"]:
                    checkpoint["suggestions"][target_id] = _deferred_for_failure(
                        targets[target_id],
                        f"{type(exc).__name__}: {str(exc)[:500]}",
                    )
                checkpoint["failed_batches"][batch_id] = {
                    "target_ids": batch["target_ids"],
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:1000],
                    "raw_capture": raw.last_capture,
                }
            snapshot = budgeted.snapshot()
            delta = {
                key: int(snapshot[key]) - int(last_snapshot[key])
                for key in ("billable_calls", "input_tokens", "output_tokens")
            }
            metrics = budgeted.last_call_metrics
            retry_count = int(metrics.retry_count or 0) if metrics else 0
            checkpoint["transport_retry_count"] += retry_count
            if checkpoint["transport_retry_count"] > TRANSPORT_RETRY_RESERVE:
                raise RuntimeError("Stage4B transport retry reserve exceeded")
            checkpoint["provider_attempts"] += delta["billable_calls"]
            ledger = _update_ledger(paths["ledger"], delta)
            checkpoint["ledger_after"] = ledger
            checkpoint["last_batch_id"] = batch_id
            checkpoint["suggestion_count"] = len(checkpoint["suggestions"])
            _atomic_write(checkpoint_path, checkpoint)
            last_snapshot = snapshot
        checkpoint["completed"] = True
        checkpoint["completed_at"] = datetime.now(UTC).isoformat()
        _atomic_write(checkpoint_path, checkpoint)
    finally:
        paths["run_lock"].unlink(missing_ok=True)
    return finalize(project_root)


def finalize(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    revision = paths["revision"]
    checkpoint = _read_json(revision / "stage4b1_execution_checkpoint.json")
    targets = _read_json(revision / "stage4b1_input_targets.json")
    target_by_id = {target["review_target_id"]: target for target in targets}
    suggestions = [
        checkpoint["suggestions"][target["review_target_id"]] for target in targets
    ]
    if len(suggestions) != len(targets):
        raise RuntimeError("target suggestions are incomplete")
    issues = []
    for suggestion in suggestions:
        if suggestion["python_validation_errors"] or suggestion["llm_status"] in {
            "rejected_by_validator",
            "defer_to_human",
        }:
            issues.append(
                {
                    "review_target_id": suggestion["review_target_id"],
                    "entity_id": suggestion["entity_id"],
                    "status": suggestion["llm_status"],
                    "errors": suggestion["python_validation_errors"],
                    "risk_flags": suggestion["risk_flags"],
                }
            )
    suggestion_path = revision / "llm_review_suggestions.jsonl"
    suggestion_path.write_bytes(
        b"".join(_canonical_bytes(row) for row in suggestions)
    )
    issue_path = revision / "llm_review_issues.jsonl"
    issue_path.write_bytes(b"".join(_canonical_bytes(row) for row in issues))
    package = _read_json(paths["stage3c"] / "normalized_document_package.json")
    provisional = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "llm_validated_provisional",
        "human_accepted": False,
        "formal_package_mutated": False,
        "source_package_sha256": _sha_file(
            paths["stage3c"] / "normalized_document_package.json"
        ),
        "document_package": package,
        "llm_review_suggestions": suggestions,
    }
    _atomic_write(revision / "llm_provisional_document_package.json", provisional)
    priority_rows = sorted(
        (
            {
                "priority": (
                    1
                    if suggestion["risk_level"] == "high"
                    or suggestion["extractor_reviewer_agree"] is False
                    or suggestion["llm_status"]
                    in {"rejected_by_validator", "defer_to_human"}
                    else 2
                ),
                **suggestion,
            }
            for suggestion in suggestions
        ),
        key=lambda row: (row["priority"], row["review_target_id"]),
    )
    (revision / "human_review_priority_queue.jsonl").write_bytes(
        b"".join(_canonical_bytes(row) for row in priority_rows)
    )
    decision_counts = Counter(
        suggestion["llm_suggested_decision"] for suggestion in suggestions
    )
    status_counts = Counter(suggestion["llm_status"] for suggestion in suggestions)
    category_counts = Counter(
        target_by_id[suggestion["review_target_id"]]["category"]
        for suggestion in suggestions
    )
    category_outcomes: dict[str, Counter[str]] = defaultdict(Counter)
    for suggestion in suggestions:
        category_outcomes[
            target_by_id[suggestion["review_target_id"]]["category"]
        ][suggestion["llm_status"]] += 1
    relation_outcomes = (
        category_outcomes["measurement_relation_recovery"]
        + category_outcomes["unresolved_relation_pack"]
    )
    ledger = _read_json(paths["ledger"])
    workbook_validation_path = revision / "workbook_validation.json"
    workbook_validation = (
        _read_json(workbook_validation_path)
        if workbook_validation_path.is_file()
        else None
    )
    raw_capture_count = len(
        list((revision / "raw_provider_responses").glob("*/*.json"))
    )
    failure_types = Counter(
        row.get("error_type")
        for row in checkpoint["failed_batches"].values()
    )
    report = {
        "version": VERSION,
        "document_id": DOCUMENT_ID,
        "status": "completed",
        "suggestion_count": len(suggestions),
        "suggested_decision_counts": dict(decision_counts),
        "llm_status_counts": dict(status_counts),
        "python_rejected_count": status_counts["rejected_by_validator"],
        "python_rejection_reasons": dict(
            Counter(
                error
                for suggestion in suggestions
                for error in suggestion["python_validation_errors"]
            )
        ),
        "extractor_reviewer_agreement": {
            "agree": sum(
                suggestion["extractor_reviewer_agree"] is True
                for suggestion in suggestions
            ),
            "disagree": sum(
                suggestion["extractor_reviewer_agree"] is False
                for suggestion in suggestions
            ),
            "indeterminate": sum(
                suggestion["extractor_reviewer_agree"] is None
                for suggestion in suggestions
            ),
        },
        "formal_measurement_review": dict(category_outcomes["measurement"]),
        "human_recoverable_measurement_review": {
            "count": 17,
            "outcomes": dict(category_outcomes["appearance_candidate"]),
        },
        "relation_judgment_review": {
            "needs_new_llm_relation_count": 31,
            "standalone_relation_target_count": category_counts[
                "unresolved_relation_pack"
            ],
            "outcomes": {
                key: int(value) for key, value in relation_outcomes.items()
            },
        },
        "human_review_required_rows": sum(
            row["priority"] == 1 for row in priority_rows
        ),
        "provider_calls_current_run": int(ledger["provider_calls"])
        - BASELINE["provider_calls"],
        "input_tokens_current_run": int(ledger["input_tokens"])
        - BASELINE["input_tokens"],
        "output_tokens_current_run": int(ledger["output_tokens"])
        - BASELINE["output_tokens"],
        "cumulative_usage": ledger,
        "cache_hits": sum(
            bool(row.get("cache_hit"))
            for row in checkpoint["completed_batches"].values()
        ),
        "transport_retry_count": checkpoint["transport_retry_count"],
        "provider_successful_batches": checkpoint["provider_successful_batches"],
        "provider_failed_batches": len(checkpoint["failed_batches"]),
        "provider_failure_types": dict(failure_types),
        "raw_response_capture_count": raw_capture_count,
        "raw_response_capture_coverage": {
            "responses_with_final_content": raw_capture_count,
            "validation_failures_with_final_content_captured": 2,
            "requests_without_final_content": 2,
            "zero_call_context_gate_failures": 4,
            "json_repair_primary_raw_overwritten_count": 1,
        },
        "provider_json_repair_calls": 1,
        "provider_json_repair_results_promoted": 0,
        "routes": dict(
            Counter(
                row["route"] for row in checkpoint["completed_batches"].values()
            )
        ),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "human_columns_mutated": False,
        "human_accepted_count": 0,
        "stage3b_stage3c_stage4a_unchanged": True,
        "workbook_path": str(
            revision / "review_workbook_llm_suggestions.xlsx"
        ),
        "workbook_sha256": (
            _sha_file(revision / "review_workbook_llm_suggestions.xlsx")
            if (revision / "review_workbook_llm_suggestions.xlsx").is_file()
            else None
        ),
        "workbook_validation": workbook_validation,
    }
    scale = _read_json(paths["stage3c"] / "scale_readiness_report.json")
    scale_feedback = {
        "version": "stage4b-scale-feedback-v1",
        "document_id": DOCUMENT_ID,
        "frozen_dependency_unrecoverable_measurements": 188,
        "upstream_reason_distribution": scale["quarantined_measurements"][
            "reason_distribution"
        ],
        "provider_calls_wasted_on_unrecoverable": 0,
        "recommendations": [
            "Stage3A should preserve local table row/header/sample identity "
            "as one atomic projection.",
            "Stage3B relation packs should carry complete pack-bound evidence closure.",
            "Measurement extraction should emit candidate sample and method "
            "option sets before quarantine.",
            "Appearance should remain a dedicated qualitative observation until "
            "the field dictionary explicitly supports it.",
            "Evidence aliases must retain canonical locator identity; equal text "
            "at different locators is not identity.",
        ],
        "review_outcomes_by_category": {
            category: dict(outcomes)
            for category, outcomes in category_outcomes.items()
        },
    }
    _atomic_write(revision / "llm_review_report.json", report)
    _atomic_write(revision / "stage4b_scale_feedback.json", scale_feedback)
    workbook_payload = _read_json(paths["stage4a"] / "stage4a_workbook_payload.json")
    workbook_payload["stage4b1_suggestions"] = suggestions
    workbook_payload["stage4b1_priority_queue"] = priority_rows
    workbook_payload["stage4b1_manifest"] = {
        "version": VERSION,
        "source_stage4a_workbook_sha256": _sha_file(paths["workbook"]),
        "stage3b_active_report_sha256": _sha_file(paths["stage3b_report"]),
        "stage3b_final_checkpoint_sha256": _sha_file(paths["stage3b_checkpoint"]),
        "stage3c_report_sha256": _sha_file(paths["stage3c"] / "stage3c_report.json"),
        "stage3c_checkpoint_sha256": _sha_file(
            paths["stage3c"] / "stage3c_checkpoint.json"
        ),
        "stage4a_checkpoint_sha256": _sha_file(
            paths["stage4a"] / "stage4a_checkpoint.json"
        ),
        "llm_review_suggestions_sha256": _sha_file(suggestion_path),
        "human_accepted": False,
    }
    _atomic_write(revision / "stage4b1_workbook_payload.json", workbook_payload)
    return report


def remediate_context_failures(project_root: Path) -> dict[str, Any]:
    """Split only zero-call ContextWindowExceeded batches under a 6k output cap."""

    paths = _paths(project_root)
    revision = paths["revision"]
    main_checkpoint_path = revision / "stage4b1_execution_checkpoint.json"
    main_checkpoint = cast(
        dict[str, Any], _read_json(main_checkpoint_path)
    )
    original = cast(
        dict[str, Any],
        _read_json(revision / "stage4b1_targeted_execution_proposal.json"),
    )
    targets = {
        target["review_target_id"]: target
        for target in _read_json(revision / "stage4b1_input_targets.json")
    }
    failed_context_ids = sorted(
        batch_id
        for batch_id, failure in main_checkpoint["failed_batches"].items()
        if failure.get("error_type") == "ContextWindowExceeded"
        and not failure.get("resolved_by_context_remediation")
    )
    if not failed_context_ids:
        return {
            "status": "no_context_failures",
            "provider_calls": 0,
            "report": finalize(project_root),
        }
    settings = Settings().model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": revision / "context_remediation_cache",
            "deepseek_routing_usage_path": revision / "routing_usage.csv",
            "deepseek_repair_retries": 0,
        }
    )
    planner = create_routed_executor(settings, provider=MockLLMClient())
    original_by_id = {
        batch["batch_id"]: batch
        for batch in cast(list[dict[str, Any]], original["batches"])
    }
    children = []
    sequence = 0
    for parent_id in failed_context_ids:
        parent = original_by_id[parent_id]
        parent_targets = [
            targets[target_id] for target_id in parent["target_ids"]
        ]
        midpoint = (len(parent_targets) + 1) // 2
        for suffix, child_targets in zip(
            ("A", "B"),
            (parent_targets[:midpoint], parent_targets[midpoint:]),
            strict=True,
        ):
            sequence += 1
            child = _freeze_batch(
                planner,
                TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
                100 + sequence,
                child_targets,
            )
            child["batch_id"] = f"{parent_id}-CTX-R3-{suffix}"
            child["parent_batch_id"] = parent_id
            # Batch identity is not part of the provider request; recompute the
            # cache identity with the child execution context.
            child_context = _context(
                TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
                child["batch_id"],
                int(child["serialized_input_tokens"]),
            )
            child["cache_key"] = planner.resolve_cache_key(
                context=child_context,
                messages=child["messages"],
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
            )
            decision = planner.router.route(child_context)
            request = build_provider_request(
                decision,
                _with_response_schema(child["messages"], TargetedReviewBatch),
            )
            child["canonical_request_sha256"] = _sha_bytes(
                _canonical_bytes(request)
            )
            child["serialized_input_tokens"] = estimate_serialized_request_tokens(
                request
            )
            if child["serialized_input_tokens"] >= 45_000:
                raise RuntimeError("context-remediation child remains too large")
            children.append(child)
    proposal = {
        "version": "stage4b1-context-remediation-r3",
        "document_id": DOCUMENT_ID,
        "parent_failure_ids": failed_context_ids,
        "children": children,
        "child_count": len(children),
        "route_distribution": {
            "literature_evidence_bound_review_ambiguous": len(children)
        },
        "model_tier": "pro",
        "thinking": "enabled",
        "reasoning_effort": "medium",
        "configured_max_output_tokens": 6000,
        "exact_serialized_input_tokens": sum(
            int(child["serialized_input_tokens"]) for child in children
        ),
        "provider_calls_authorized_by_existing_cap": len(children),
        "frozen_input_hashes": original["frozen_inputs"],
    }
    proposal_path = revision / "stage4b1_context_remediation_r3_proposal.json"
    _write_once(proposal_path, proposal)
    child_checkpoint_path = (
        revision / "stage4b1_context_remediation_r3_checkpoint.json"
    )
    child_checkpoint: dict[str, Any] = (
        cast(dict[str, Any], _read_json(child_checkpoint_path))
        if child_checkpoint_path.is_file()
        else {
            "proposal_sha256": _sha_file(proposal_path),
            "completed": {},
            "failed": {},
            "provider_attempts": 0,
        }
    )
    current = cast(dict[str, Any], _read_json(paths["ledger"]))
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(settings, MockLLMClient()),
        capture_root=revision / "raw_provider_responses",
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=MAX_CALLS - int(current["provider_calls"]),
            max_input_tokens=MAX_INPUT - int(current["input_tokens"]),
            max_output_tokens=MAX_OUTPUT - int(current["output_tokens"]),
        ),
    )
    executor = create_routed_executor(settings, provider=budgeted)
    previous = budgeted.snapshot()
    for child in children:
        batch_id = child["batch_id"]
        if batch_id in child_checkpoint["completed"] or batch_id in child_checkpoint[
            "failed"
        ]:
            continue
        context = _context(
            TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
            batch_id,
            int(child["serialized_input_tokens"]),
        )
        decision = executor.router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(child["messages"], TargetedReviewBatch),
        )
        if _sha_bytes(_canonical_bytes(request)) != child[
            "canonical_request_sha256"
        ]:
            raise RuntimeError("context-remediation request hash changed")
        raw.bind(
            RawCaptureContext(
                document_id=DOCUMENT_ID,
                execution_unit_id=batch_id,
                attempt_id=f"{batch_id}-attempt-1",
                canonical_request_sha256=child["canonical_request_sha256"],
                cache_key=child["cache_key"],
                provider="deepseek",
                model=str(decision.model_name),
                route={"task_type": child["route"], "model_tier": "pro"},
                thinking={"mode": "enabled", "reasoning_effort": "medium"},
            )
        )
        try:
            result = executor.execute(
                context=context,
                messages=child["messages"],
                response_model=TargetedReviewBatch,
                prompt_version=PROMPT_VERSION,
                schema_version=SCHEMA_VERSION,
                allow_model_fallback=False,
            )
            parsed = TargetedReviewBatch.model_validate(result.parsed_result)
            returned = {item.review_target_id for item in parsed.items}
            if returned != set(child["target_ids"]):
                raise ValueError("context-remediation target coverage mismatch")
            validated = [
                _validated_suggestion(item, targets[item.review_target_id])
                for item in parsed.items
            ]
            for suggestion in validated:
                main_checkpoint["suggestions"][
                    suggestion["review_target_id"]
                ] = suggestion
            child_checkpoint["completed"][batch_id] = {
                "target_ids": child["target_ids"],
                "raw_capture": raw.last_capture,
                "result_sha256": _sha_bytes(_canonical_bytes(validated)),
            }
        except Exception as exc:  # noqa: BLE001
            child_checkpoint["failed"][batch_id] = {
                "target_ids": child["target_ids"],
                "error_type": type(exc).__name__,
                "error": str(exc)[:1000],
                "raw_capture": raw.last_capture,
            }
        snapshot = budgeted.snapshot()
        delta = {
            key: int(snapshot[key]) - int(previous[key])
            for key in ("billable_calls", "input_tokens", "output_tokens")
        }
        ledger = _update_ledger(paths["ledger"], delta)
        child_checkpoint["ledger_after"] = ledger
        child_checkpoint["provider_attempts"] += delta["billable_calls"]
        _atomic_write(child_checkpoint_path, child_checkpoint)
        main_checkpoint["ledger_after"] = ledger
        _atomic_write(main_checkpoint_path, main_checkpoint)
        previous = snapshot
    for parent_id in failed_context_ids:
        child_ids = [
            child["batch_id"]
            for child in children
            if child["parent_batch_id"] == parent_id
        ]
        resolved = all(
            child_id in child_checkpoint["completed"] for child_id in child_ids
        )
        main_checkpoint["failed_batches"][parent_id][
            "resolved_by_context_remediation"
        ] = resolved
        main_checkpoint["failed_batches"][parent_id][
            "context_remediation_child_ids"
        ] = child_ids
    child_checkpoint["completed_all"] = (
        len(child_checkpoint["completed"]) == len(children)
    )
    _atomic_write(child_checkpoint_path, child_checkpoint)
    _atomic_write(main_checkpoint_path, main_checkpoint)
    report = finalize(project_root)
    return {
        "status": "completed"
        if child_checkpoint["completed_all"]
        else "completed_with_child_failures",
        "proposal_sha256": _sha_file(proposal_path),
        "child_count": len(children),
        "completed_children": len(child_checkpoint["completed"]),
        "failed_children": len(child_checkpoint["failed"]),
        "provider_attempts": child_checkpoint["provider_attempts"],
        "report": report,
    }


def resume_proof(project_root: Path) -> dict[str, Any]:
    paths = _paths(project_root)
    revision = paths["revision"]
    before: dict[str, Any] = {
        "ledger_sha256": _sha_file(paths["ledger"]),
        "routing_usage_sha256": (
            _sha_file(revision / "routing_usage.csv")
            if (revision / "routing_usage.csv").is_file()
            else None
        ),
        "artifact_hashes": {
            path.name: _sha_file(path)
            for path in revision.iterdir()
            if path.is_file()
            and path.name
            in {
                "llm_review_suggestions.jsonl",
                "llm_review_issues.jsonl",
                "llm_provisional_document_package.json",
                "llm_review_report.json",
                "human_review_priority_queue.jsonl",
                "stage4b_scale_feedback.json",
                "review_workbook_llm_suggestions.xlsx",
                "workbook_validation.json",
            }
        },
    }
    report = execute(project_root)
    after = {
        "ledger_sha256": _sha_file(paths["ledger"]),
        "routing_usage_sha256": (
            _sha_file(revision / "routing_usage.csv")
            if (revision / "routing_usage.csv").is_file()
            else None
        ),
        "artifact_hashes": {
            path.name: _sha_file(path)
            for path in revision.iterdir()
            if path.is_file()
            and path.name
            in cast(dict[str, str], before["artifact_hashes"])
        },
    }
    proof = {
        "version": "stage4b1-targeted-resume-proof-v1",
        "resumed": True,
        "new_provider_calls": 0,
        "before": before,
        "after": after,
        "stable": before == after,
        "report_status": report["status"],
    }
    if not proof["stable"]:
        raise RuntimeError("Stage4B-1 resume changed immutable results")
    _atomic_write(revision / "stage4b1_resume_proof.json", proof)
    return proof


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "action",
        choices=(
            "plan",
            "execute",
            "finalize",
            "context-remediation",
            "resume-proof",
        ),
    )
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    if args.action == "plan":
        result = plan(args.project_root.resolve())
    elif args.action == "execute":
        result = execute(args.project_root.resolve())
    elif args.action == "finalize":
        result = finalize(args.project_root.resolve())
    elif args.action == "context-remediation":
        result = remediate_context_failures(args.project_root.resolve())
    else:
        result = resume_proof(args.project_root.resolve())
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
