"""Deterministic zero-provider planning for Literature V2 Canary Stage 3A."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CompletenessAuditResponse,
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    TestMeasurementExtractionResponse,
)
from backend.domain.literature_v2 import (
    CandidateContextPack,
    ChunkCategory,
    DocumentType,
    SectionRole,
    TableCandidateType,
    TablePurpose,
)
from backend.domain.pu_literature_fields import StorageCategory
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.models import (
    ModelTier,
    RiskLevel,
    RouteDecision,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_batch_execution import CanaryRouter
from backend.services.literature.canary_stage2_remediation import NoProviderCallsAllowed
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set
from backend.services.literature.stage3a_field_catalog import catalog_prompt_block
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    PROCEDURE_PROMPT_VERSION,
    SAMPLE_FORMULATION_PROMPT_VERSION,
    TEST_MEASUREMENT_PROMPT_VERSION,
    _build_validation_context,
    _load_prompt,
    _load_stage2_artifacts,
    _request_payload,
)

VERSION = "canary-stage3a-plan-r1"
STAGE2_REVISION = "canary-stage2-execution-r2"
OUTPUT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1"
STAGE2_EXECUTION_REL = (
    "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2"
)
DOCUMENT_ORDER = (
    "LIT-BE96EA1BB581",
    "PAT-7A94C83A6C17",
    "LIT-E41A64C91F28",
)
BASELINE = {
    "LIT-BE96EA1BB581": {
        "billable_calls": 23,
        "input_tokens": 175_636,
        "output_tokens": 41_560,
    },
    "PAT-7A94C83A6C17": {
        "billable_calls": 15,
        "input_tokens": 102_550,
        "output_tokens": 21_854,
    },
    "LIT-E41A64C91F28": {
        "billable_calls": 50,
        "input_tokens": 529_078,
        "output_tokens": 131_657,
    },
}
AGGREGATE_BASELINE = {
    "billable_calls": 88,
    "input_tokens": 807_264,
    "output_tokens": 195_071,
}
TASK_TYPES = (
    "sample_formulation",
    "procedure",
    "test_method",
    "measurement",
)
TARGET_CATEGORIES = {
    "sample_formulation": {
        ChunkCategory.SAMPLE_DEFINITION.value,
        ChunkCategory.FORMULATION.value,
    },
    "procedure": {ChunkCategory.PROCEDURE.value},
    "test_method": {ChunkCategory.TEST_METHOD.value},
    "measurement": {
        ChunkCategory.MEASUREMENT.value,
        ChunkCategory.OBSERVATION.value,
    },
}
TABLE_PURPOSE_TASKS = {
    TablePurpose.FORMULATION.value: "sample_formulation",
    TablePurpose.SAMPLE_DEFINITION.value: "sample_formulation",
    TablePurpose.PROCEDURE.value: "procedure",
    TablePurpose.TEST_CONDITION.value: "test_method",
    TablePurpose.MEASUREMENT.value: "measurement",
}
EXCLUDED_ROLES = {
    DocumentType.JOURNAL_ARTICLE.value: {
        SectionRole.REFERENCE.value,
        SectionRole.ABSTRACT.value,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY.value,
    },
    DocumentType.PATENT.value: {
        SectionRole.PATENT_CLAIMS.value,
        SectionRole.INTRODUCTION_BACKGROUND.value,
        SectionRole.REFERENCE.value,
    },
    DocumentType.MASTER_THESIS.value: {
        SectionRole.THESIS_LITERATURE_REVIEW.value,
        SectionRole.INTRODUCTION_BACKGROUND.value,
        SectionRole.REFERENCE.value,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY.value,
    },
    DocumentType.DOCTORAL_THESIS.value: {
        SectionRole.THESIS_LITERATURE_REVIEW.value,
        SectionRole.INTRODUCTION_BACKGROUND.value,
        SectionRole.REFERENCE.value,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY.value,
    },
}


class CanaryStage3APlanningError(RuntimeError):
    """Raised when immutable Stage 3A planning cannot be proven safe."""


class CanaryStage3APlanningRouter(CanaryRouter):
    """Apply the production Stage 3A output ceiling and narrow medium route."""

    def route(self, context: TaskContext) -> RouteDecision:
        decision = super().route(context)
        route_class = str((context.metadata or {}).get("stage3a_route_class") or "local")
        effort: str | None
        if route_class == "semantic_ambiguity":
            model_name = self.policy.pro_model
            model = self.policy.model_config_for(model_name)
            tier = ModelTier.PRO
            thinking = ThinkingMode.ENABLED
            effort = "medium"
        else:
            model_name = str(decision.model_name)
            model = self.policy.model_config_for(model_name)
            tier = decision.model_tier
            thinking = decision.thinking_mode
            effort = decision.reasoning_effort
        maximum_output = 6_000
        safety = max(
            self.policy.safety_margin_tokens,
            math.ceil(model.context_window * self.policy.safety_margin_fraction),
        )
        result = decision.model_copy(
            update={
                "model_name": model_name,
                "configured_model_alias": model_name,
                "model_tier": tier,
                "thinking_mode": thinking,
                "reasoning_effort": effort,
                "max_output_tokens": maximum_output,
                "model_context_window": model.context_window,
                "safety_margin_tokens": safety,
                "effective_input_limit": model.context_window - maximum_output - safety,
                "max_concurrency": 1,
                "allow_model_fallback": False,
            }
        )
        if result.reasoning_effort in {"high", "max"}:
            raise CanaryStage3APlanningError("Pro/high is forbidden")
        return result


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _payload_sha(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def _atomic_write(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_once(path: Path, value: Any) -> str:
    content = _canonical_bytes(value)
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3APlanningError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, content)
    return _sha(path)


def _write_once_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    content = b"".join(_canonical_bytes(row) for row in rows)
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3APlanningError(f"write-once artifact changed: {path}")
    else:
        _atomic_write(path, content)
    return _sha(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CanaryStage3APlanningError(f"expected JSON object: {path}")
    return cast(dict[str, Any], value)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _stage2_dir(settings: Settings, document_id: str) -> Path:
    return (
        settings.literature_v2_stage2_root
        / "real"
        / document_id
        / "revisions"
        / STAGE2_REVISION
        / "active_artifacts"
    )


def _output_root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _manifest_rows(settings: Settings) -> dict[str, dict[str, str]]:
    with settings.literature_v2_manifest_path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return {
        str(row.get("document_id")): {str(key): str(value or "") for key, value in row.items()}
        for row in rows
        if str(row.get("document_id")) in DOCUMENT_ORDER
    }


def _evidence_index(artifacts: dict[str, Any]) -> list[dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for chunk in artifacts["chunks"]:
        for evidence_id in chunk.get("evidence_ids") or []:
            records[str(evidence_id)] = {
                "evidence_id": str(evidence_id),
                "source_page_ids": chunk.get("source_page_ids") or [],
                "source_block_ids": chunk.get("source_block_ids") or [],
                "source_table_ids": chunk.get("source_table_ids") or [],
                "source_cell_ids": chunk.get("source_cell_ids") or [],
                "quote_sha256": hashlib.sha256(
                    str(chunk.get("text") or "").encode()
                ).hexdigest(),
            }
    for table in artifacts["table_semantics"]:
        for cell in table.get("physical_cells") or []:
            evidence_id = str(cell.get("evidence_id") or "")
            if not evidence_id:
                continue
            records[evidence_id] = {
                "evidence_id": evidence_id,
                "source_page_ids": [
                    cell.get("locator", {}).get("source_page_id")
                    or table.get("source_page_id")
                ],
                "source_block_ids": [
                    cell.get("locator", {}).get("source_block_id")
                ],
                "source_table_ids": [str(table.get("table_id"))],
                "source_cell_ids": [str(cell.get("cell_id"))],
                "quote_sha256": hashlib.sha256(
                    str(cell.get("raw_text") or "").encode()
                ).hexdigest(),
                "locator": cell.get("locator"),
            }
    return [records[key] for key in sorted(records)]


def _freeze_stage2(settings: Settings) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_literature_v2_config(settings.literature_v2_config)
    manifest_validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not manifest_validation.valid:
        raise CanaryStage3APlanningError("corpus manifest invalid")
    execution_root = settings.project_root / STAGE2_EXECUTION_REL
    aggregate_ledger = _read_json(execution_root / "canary_stage2_r2_aggregate_ledger.json")
    if aggregate_ledger.get("cumulative_usage") != AGGREGATE_BASELINE:
        raise CanaryStage3APlanningError("Canary cumulative ledger baseline changed")
    resume = _read_json(execution_root / "canary_stage2_r2_resume_proof.json")
    if not (
        resume.get("resumed") is True
        and int(resume.get("provider_calls_added", -1)) == 0
        and resume.get("unchanged") is True
    ):
        raise CanaryStage3APlanningError("Stage2 resume proof invalid")
    rows = _manifest_rows(settings)
    frozen: dict[str, Any] = {}
    loaded: dict[str, Any] = {}
    total_blocks = 0
    total_chunks = 0
    for document_id in DOCUMENT_ORDER:
        stage2_dir = _stage2_dir(settings, document_id)
        lock_paths = (
            settings.literature_v2_stage2_root / "real" / document_id / "run.lock",
            settings.literature_v2_stage3a_root / "real" / document_id / "run.lock",
        )
        if any(path.exists() for path in lock_paths):
            raise CanaryStage3APlanningError(f"active run.lock: {document_id}")
        validation = validate_stage2_artifact_set(stage2_dir)
        if not validation["valid"]:
            raise CanaryStage3APlanningError(f"Stage2 invalid: {document_id}")
        pointer_path = stage2_dir.parents[2] / "stage2_active_revision.json"
        pointer = _read_json(pointer_path)
        if pointer.get("active_revision") != STAGE2_REVISION:
            raise CanaryStage3APlanningError(f"inactive Stage2 revision: {document_id}")
        artifacts = _load_stage2_artifacts(stage2_dir)
        usage = _read_json(stage2_dir / "usage_report.json")
        actual_usage = {
            "billable_calls": int(usage["provider_calls"]),
            "input_tokens": int(usage["input_tokens"]),
            "output_tokens": int(usage["output_tokens"]),
        }
        if actual_usage != BASELINE[document_id]:
            raise CanaryStage3APlanningError(f"document ledger changed: {document_id}")
        manifest_row = rows.get(document_id)
        if manifest_row is None:
            raise CanaryStage3APlanningError(f"manifest row missing: {document_id}")
        source_sha = str(artifacts["document_profile"]["source_hash"])
        if manifest_row.get("sha256") != source_sha:
            raise CanaryStage3APlanningError(f"source SHA changed: {document_id}")
        section_blocks = [
            str(block_id)
            for section in artifacts["section_map"]
            for block_id in section.get("source_block_ids") or []
        ]
        if len(section_blocks) != len(set(section_blocks)):
            raise CanaryStage3APlanningError(f"duplicate Stage2 block disposition: {document_id}")
        chunks = artifacts["chunks"]
        classifications = artifacts["chunk_classification"]
        if {row["chunk_id"] for row in chunks} != {
            row["chunk_id"] for row in classifications
        }:
            raise CanaryStage3APlanningError(f"chunk coverage changed: {document_id}")
        evidence = _evidence_index(artifacts)
        artifact_names = (
            "document_profile.json",
            "section_map.jsonl",
            "chunks.jsonl",
            "chunk_classification.jsonl",
            "candidate_context_packs.jsonl",
            "table_semantics.jsonl",
            "usage_report.json",
            "stage2_report.json",
            "stage2_checkpoint.json",
            "artifact_manifest.json",
            "artifact_validation.json",
        )
        frozen[document_id] = {
            "document_id": document_id,
            "source_sha256": source_sha,
            "corpus_manifest_row": manifest_row,
            "corpus_manifest_row_sha256": _payload_sha(manifest_row),
            "stage2_revision": STAGE2_REVISION,
            "stage2_active_revision_pointer_sha256": _sha(pointer_path),
            "stage2_artifact_sha256": {
                name: _sha(stage2_dir / name) for name in artifact_names
            },
            "evidence_anchor_count": len(evidence),
            "evidence_anchor_index_sha256": _payload_sha(evidence),
            "source_block_coverage": {
                "covered": len(section_blocks),
                "unique": len(set(section_blocks)),
            },
            "chunk_coverage": {
                "chunks": len(chunks),
                "classifications": len(classifications),
            },
            "context_pack_count": len(artifacts["candidate_context_packs"]),
            "table_count": len(artifacts["table_semantics"]),
            "sunk_usage": actual_usage,
            "stage2_document_ledger_sha256": _sha(
                execution_root / "ledgers" / f"{document_id}.json"
            ),
            "stage2_routing_log_sha256": _sha(
                execution_root / "routing" / document_id / "routing_usage.csv"
            ),
        }
        loaded[document_id] = artifacts
        total_blocks += len(section_blocks)
        total_chunks += len(chunks)
    if total_blocks != 2_630 or total_chunks != 240:
        raise CanaryStage3APlanningError(
            f"Stage2 coverage baseline changed: blocks={total_blocks}; chunks={total_chunks}"
        )
    frozen["aggregate"] = {
        "version": VERSION,
        "corpus_manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "stage2_aggregate_ledger_sha256": _sha(
            execution_root / "canary_stage2_r2_aggregate_ledger.json"
        ),
        "stage2_resume_proof_sha256": _sha(
            execution_root / "canary_stage2_r2_resume_proof.json"
        ),
        "sunk_usage": AGGREGATE_BASELINE,
        "source_block_coverage": {"covered": total_blocks, "total": 2_630},
        "chunk_coverage": {"covered": total_chunks, "total": 240},
        "provider_calls_during_planning": 0,
    }
    return frozen, loaded


def _collect_values(value: Any, key: str) -> list[str]:
    values: list[str] = []
    if isinstance(value, dict):
        for child_key, child in value.items():
            if child_key == key and isinstance(child, list):
                values.extend(str(item) for item in child)
            else:
                values.extend(_collect_values(child, key))
    elif isinstance(value, list):
        for child in value:
            values.extend(_collect_values(child, key))
    return values


def _stage2_unresolved_handoff(settings: Settings) -> list[dict[str, Any]]:
    stage2_execution = settings.project_root / STAGE2_EXECUTION_REL
    stage2_plan = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/canary_stage2_remediation_r2"
    )
    rows: list[dict[str, Any]] = []
    for document_id in DOCUMENT_ORDER:
        progress = _read_json(
            stage2_execution / "documents" / document_id / "execution_progress.json"
        )
        units = {
            row["execution_id"]: row
            for row in _read_jsonl(stage2_plan / document_id / "stage2_r2_execution_units.jsonl")
        }
        chunks = {
            row["chunk_id"]: row
            for row in _read_jsonl(_stage2_dir(settings, document_id) / "chunks.jsonl")
        }
        for execution_id, state in sorted((progress.get("units") or {}).items()):
            if state.get("status") != "terminal_unresolved":
                continue
            unit = units[execution_id]
            payload = json.loads(unit["messages"][1]["content"])
            raw_paths = sorted(
                (stage2_execution / "raw_provider_responses" / document_id / execution_id).glob(
                    "*.json"
                )
            )
            raw = _read_json(raw_paths[-1]) if raw_paths else {}
            target_ids = [str(value) for value in unit.get("target_ids") or []]
            block_ids = [str(value) for value in unit.get("block_ids") or []]
            page_ids: set[str] = set()
            locators: list[dict[str, Any]] = []
            if unit["stage"] == "section_map":
                page_indices = sorted(
                    {
                        int(page)
                        for segment in payload.get("segments") or []
                        for page in segment.get("page_indices") or []
                    }
                )
                page_ids.update(f"page-index:{page}" for page in page_indices)
                locators.extend(
                    {
                        "segment_id": segment.get("segment_id"),
                        "heading": segment.get("heading"),
                        "page_indices": segment.get("page_indices") or [],
                        "block_ids": segment.get("block_ids") or [],
                    }
                    for segment in payload.get("segments") or []
                )
            else:
                for target_id in target_ids:
                    chunk = chunks.get(target_id) or {}
                    page_ids.update(str(value) for value in chunk.get("source_page_ids") or [])
                    locators.append(
                        {
                            "chunk_id": target_id,
                            "source_page_ids": chunk.get("source_page_ids") or [],
                            "source_block_ids": chunk.get("source_block_ids") or [],
                            "source_table_ids": chunk.get("source_table_ids") or [],
                        }
                    )
            evidence_ids = sorted(set(_collect_values(payload, "evidence_ids")))
            rows.append(
                {
                    "document_id": document_id,
                    "execution_unit_id": execution_id,
                    "unresolved_type": (
                        "section_map_coverage_mismatch"
                        if unit["stage"] == "section_map"
                        else "chunk_classification_missing_target"
                    ),
                    "target_ids": target_ids,
                    "block_ids": block_ids,
                    "source_page_ids": sorted(page_ids),
                    "source_locators": locators,
                    "raw_response_sha256": raw.get("raw_content_sha256"),
                    "raw_response_artifact_sha256": (
                        _sha(raw_paths[-1]) if raw_paths else None
                    ),
                    "evidence_ids": evidence_ids,
                    "unresolved_reason": state.get("error"),
                    "downstream_handling": "ambiguous_stage2_context",
                    "stage2_context_unresolved": True,
                    "direct_promotion_allowed": False,
                }
            )
    if len(rows) != 4:
        raise CanaryStage3APlanningError(f"expected four Stage2 unresolved units, got {len(rows)}")
    return rows


def _table_inventory(artifacts: dict[str, Any], document_id: str) -> list[dict[str, Any]]:
    document_type = str(artifacts["document_profile"]["document_type"])
    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    table_scopes: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pack_row in artifacts["candidate_context_packs"]:
        pack = CandidateContextPack.model_validate(pack_row)
        roles = {
            str(role)
            for chunk_id in pack.chunk_ids
            for role in (chunk_by_id.get(chunk_id) or {}).get("section_roles") or []
        }
        excluded_roles = EXCLUDED_ROLES.get(document_type, set())
        source_scope_eligible = (
            pack.context_scope.value == "primary"
            and not (bool(roles) and roles <= excluded_roles)
        )
        for table_id in pack.table_context_ids:
            table_scopes[table_id].append(
                {
                    "context_pack_id": pack.context_pack_id,
                    "context_scope": pack.context_scope.value,
                    "section_roles": sorted(roles),
                    "source_scope_eligible": source_scope_eligible,
                }
            )
    rows: list[dict[str, Any]] = []
    for table in artifacts["table_semantics"]:
        table_id = str(table["table_id"])
        cells = table.get("physical_cells") or []
        header_ids = {str(value) for value in table.get("header_cell_ids") or []}
        data_cells = [
            cell
            for cell in cells
            if str(cell.get("raw_text") or "").strip()
            and str(cell.get("cell_id")) not in header_ids
        ]
        locator_complete = bool(data_cells) and all(
            cell.get("evidence_id")
            and cell.get("locator", {}).get("locator_type") == "table_cell"
            and cell.get("locator", {}).get("table_row_index") is not None
            and cell.get("locator", {}).get("table_column_index") is not None
            for cell in data_cells
        )
        header_paths = sorted(
            {
                tuple(
                    str(value)
                    for value in cell.get("locator", {}).get("table_header_path") or []
                )
                for cell in data_cells
                if cell.get("locator", {}).get("table_header_path")
            }
        )
        header_resolved = bool(header_ids or header_paths)
        purposes = [str(value) for value in table.get("purposes") or []]
        relevant_purposes = [value for value in purposes if value in TABLE_PURPOSE_TASKS]
        scope_rows = table_scopes.get(table_id, [])
        source_scope_eligible = not scope_rows or any(
            row["source_scope_eligible"] for row in scope_rows
        )
        sample_axis = [str(value) for value in table.get("sample_column_cell_ids") or []]
        material_axis = [str(value) for value in table.get("material_row_cell_ids") or []]
        candidate_type = str(table.get("candidate_type") or "uncertain")
        if not source_scope_eligible:
            disposition = "header_context_only"
        elif candidate_type == TableCandidateType.FIGURE_AXIS.value:
            disposition = "figure_axis_excluded"
        elif candidate_type != TableCandidateType.DATA_TABLE.value:
            disposition = "table_structure_unresolved"
        elif not locator_complete:
            disposition = "unresolved_table_cell"
        elif not header_resolved or not relevant_purposes:
            disposition = "header_context_only"
        elif (
            TablePurpose.MEASUREMENT.value in relevant_purposes
            and not sample_axis
        ) or (
            set(relevant_purposes)
            & {TablePurpose.FORMULATION.value, TablePurpose.SAMPLE_DEFINITION.value}
            and not (sample_axis or material_axis)
        ):
            disposition = "table_structure_unresolved"
        else:
            disposition = "eligible"
        task_families = sorted(
            {
                TABLE_PURPOSE_TASKS[purpose]
                for purpose in relevant_purposes
                if disposition == "eligible"
            }
        )
        rows.append(
            {
                "document_id": document_id,
                "table_id": table_id,
                "caption": table.get("caption"),
                "source_page_id": table.get("source_page_id"),
                "pdf_page_index": table.get("pdf_page_index"),
                "candidate_type": candidate_type,
                "purposes": purposes,
                "header_paths": [list(path) for path in header_paths],
                "header_cell_ids": sorted(header_ids),
                "data_cell_count": len(data_cells),
                "data_cell_ids": sorted(str(cell.get("cell_id")) for cell in data_cells),
                "data_cell_evidence_ids": sorted(
                    str(cell.get("evidence_id")) for cell in data_cells if cell.get("evidence_id")
                ),
                "sample_axis_cell_ids": sample_axis,
                "material_or_property_axis_cell_ids": material_axis,
                "unit_value_basis": "explicit_header_or_raw_cell_only",
                "cell_locator_complete": locator_complete,
                "header_path_resolved": header_resolved,
                "extraction_eligibility": disposition,
                "task_families": task_families,
                "review_required": bool(table.get("review_required")),
                "review_issues": table.get("review_issues") or [],
                "source_scope_eligible": source_scope_eligible,
                "referencing_context_packs": scope_rows,
            }
        )
    return rows


def _pack_dispositions(
    *,
    document_id: str,
    artifacts: dict[str, Any],
    table_inventory: list[dict[str, Any]],
    handoff: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    profile = artifacts["document_profile"]
    document_type = str(profile["document_type"])
    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    class_by_id = {row["chunk_id"]: row for row in artifacts["chunk_classification"]}
    eligible_tables = {
        row["table_id"]: row
        for row in table_inventory
        if row["extraction_eligibility"] == "eligible"
    }
    unresolved_evidence = {
        evidence_id
        for row in handoff
        if row["document_id"] == document_id
        for evidence_id in row["evidence_ids"]
    }
    unresolved_chunks = {
        target_id
        for row in handoff
        if row["document_id"] == document_id
        and row["unresolved_type"] == "chunk_classification_missing_target"
        for target_id in row["target_ids"]
    }
    rows: list[dict[str, Any]] = []
    for index, pack_row in enumerate(artifacts["candidate_context_packs"]):
        pack = CandidateContextPack.model_validate(pack_row)
        categories = {category.value for category in pack.categories}
        roles = {
            str(role)
            for chunk_id in pack.chunk_ids
            for role in (chunk_by_id.get(chunk_id) or {}).get("section_roles") or []
        }
        text = "\n".join(
            str((chunk_by_id.get(chunk_id) or {}).get("text") or "")
            for chunk_id in pack.chunk_ids
        )
        stage2_unresolved = bool(
            set(pack.evidence_ids) & unresolved_evidence
            or set(pack.chunk_ids) & unresolved_chunks
            or any(
                "unresolved" in str((class_by_id.get(chunk_id) or {}).get("reason") or "").lower()
                for chunk_id in pack.chunk_ids
            )
        )
        explicit_claim = ChunkCategory.CLAIMS_ONLY.value in categories or (
            document_type == DocumentType.PATENT.value
            and SectionRole.PATENT_CLAIMS.value in roles
        )
        explicit_reference = (
            ChunkCategory.REFERENCE.value in categories
            or SectionRole.REFERENCE.value in roles
        )
        excluded_roles = EXCLUDED_ROLES.get(document_type, set())
        only_excluded_roles = bool(roles) and roles <= excluded_roles
        table_tasks = {
            task
            for table_id in pack.table_context_ids
            for task in eligible_tables.get(table_id, {}).get("task_families", [])
        }
        category_tasks = {
            task
            for task, target_categories in TARGET_CATEGORIES.items()
            if categories & target_categories
        }
        task_families = sorted(category_tasks | table_tasks)
        if explicit_claim:
            disposition = "excluded_claim_reference_background"
            task_families = []
            reason = "claims are not source facts"
        elif explicit_reference:
            disposition = "excluded_claim_reference_background"
            task_families = []
            reason = "reference content is not a source fact"
        elif only_excluded_roles or pack.context_scope.value == "secondary":
            disposition = "secondary_context_only"
            task_families = []
            reason = "secondary/background/summary scope"
        elif stage2_unresolved:
            disposition = "ambiguous_stage2_context"
            reason = "intersects an explicit Stage2 unresolved range"
        elif table_tasks:
            disposition = "primary_table_extraction_candidate"
            reason = "eligible table provenance and extraction purpose"
        elif task_families:
            disposition = "primary_extraction_candidate"
            reason = "primary PU extraction categories"
        elif categories & {
            ChunkCategory.DISCUSSION_ONLY.value,
            ChunkCategory.FIGURE_CAPTION.value,
            ChunkCategory.SECONDARY_SUMMARY.value,
        }:
            disposition = "secondary_context_only"
            reason = "discussion, figure caption, or summary without primary fact task"
        else:
            disposition = "no_pu_fact_expected"
            reason = "no supported Stage3A task category"
        inheritance_relation_candidate = bool(
            document_type == DocumentType.PATENT.value
            and any(marker in text for marker in ("其余同实施例", "同实施例", "same as Example"))
        )
        rows.append(
            {
                "document_id": document_id,
                "context_pack_id": pack.context_pack_id,
                "pack_index": index,
                "context_scope": pack.context_scope.value,
                "categories": sorted(categories),
                "section_roles": sorted(roles),
                "chunk_ids": pack.chunk_ids,
                "evidence_ids": pack.evidence_ids,
                "table_context_ids": pack.table_context_ids,
                "disposition": disposition,
                "disposition_reason": reason,
                "task_families": task_families,
                "stage2_context_unresolved": stage2_unresolved,
                "review_required_if_candidate_extracted": stage2_unresolved,
                "inheritance_relation_candidate": inheritance_relation_candidate,
                "inheritance_materialization_allowed_in_stage3a": False,
                "silent_drop": False,
            }
        )
    return rows


def _task_contract(task_family: str) -> tuple[str, str, type[BaseModel], TaskType]:
    if task_family == "sample_formulation":
        return (
            "sample_formulation",
            SAMPLE_FORMULATION_PROMPT_VERSION,
            SampleFormulationExtractionResponse,
            TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION,
        )
    if task_family == "procedure":
        return (
            "procedure",
            PROCEDURE_PROMPT_VERSION,
            ProcedureExtractionResponse,
            TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION,
        )
    return (
        "test_measurement",
        TEST_MEASUREMENT_PROMPT_VERSION,
        TestMeasurementExtractionResponse,
        TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION,
    )


def _catalog_for_task(task_family: str) -> str:
    if task_family == "sample_formulation":
        return catalog_prompt_block(StorageCategory.FORMULATION_FACT)
    if task_family == "procedure":
        return catalog_prompt_block(StorageCategory.PROCEDURE_STEP)
    return catalog_prompt_block(StorageCategory.MEASUREMENT)


def _local_section_key(pack: CandidateContextPack, artifacts: dict[str, Any]) -> str:
    chunk_by_id = {row["chunk_id"]: row for row in artifacts["chunks"]}
    roles = [
        str(role)
        for chunk_id in pack.chunk_ids
        for role in (chunk_by_id.get(chunk_id) or {}).get("section_roles") or []
    ]
    return roles[0] if roles else "unresolved_section"


def _request_unit(
    *,
    settings: Settings,
    executor: RoutedExecutor,
    router: CanaryStage3APlanningRouter,
    document_id: str,
    document_type: str,
    task_family: str,
    packs: list[CandidateContextPack],
    artifacts: dict[str, Any],
    route_class: str,
) -> dict[str, Any]:
    prompt_name, prompt_version, response_model, task_type = _task_contract(task_family)
    ctx = _build_validation_context(document_id, artifacts)
    payload = _request_payload(packs, artifacts, ctx)
    payload["requested_candidate_types"] = {
        "sample_formulation": ["sample_mention", "formulation_fact"],
        "procedure": ["procedure_step"],
        "test_method": ["test_method"],
        "measurement": ["measurement"],
    }[task_family]
    payload["stage3a_planning_contract"] = {
        "version": VERSION,
        "claims_secondary_promotion_forbidden": True,
        "candidate_ids_python_owned": True,
        "stage2_unresolved_candidates_require_review": True,
    }
    system = _load_prompt(settings.project_root, prompt_name) + "\n\n" + _catalog_for_task(
        task_family
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    context = TaskContext(
        task_type=task_type,
        document_id=document_id,
        document_type=document_type,
        complexity=(
            TaskComplexity.COMPLEX if route_class == "semantic_ambiguity" else TaskComplexity.SIMPLE
        ),
        risk_level=(RiskLevel.MEDIUM if route_class == "semantic_ambiguity" else RiskLevel.LOW),
        input_token_estimate=sum(pack.token_estimate for pack in packs),
        has_ambiguous_fields=route_class == "semantic_ambiguity",
        has_cross_table_context=any(pack.table_context_ids for pack in packs),
        metadata={"stage3a_route_class": route_class},
    )
    decision = router.route(context)
    structured_messages = _with_response_schema(messages, response_model)
    request = build_provider_request(decision, structured_messages)
    serialized = estimate_serialized_request_tokens(request)
    target_ids = [f"{task_family}:{pack.context_pack_id}" for pack in packs]
    execution_id = "S3A-" + hashlib.sha256(
        f"{document_id}|{task_family}|{'|'.join(target_ids)}".encode()
    ).hexdigest()[:20].upper()
    worst_case = min(
        5_900,
        500
        + len(packs)
        * {
            "sample_formulation": 650,
            "procedure": 450,
            "test_method": 500,
            "measurement": 700,
        }[task_family],
    )
    cache_key = executor.resolve_cache_key(
        context=context,
        messages=messages,
        prompt_version=prompt_version,
        schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    )
    return {
        "execution_id": execution_id,
        "unit_kind": "extraction",
        "task_family": task_family,
        "task_type": task_type.value,
        "document_id": document_id,
        "context_pack_ids": [pack.context_pack_id for pack in packs],
        "target_ids": target_ids,
        "evidence_whitelist": sorted(
            {
                evidence_id
                for pack in packs
                for evidence_id in (
                    ctx.pack_evidence[pack.context_pack_id]
                    | ctx.adjacent_pack_evidence[pack.context_pack_id]
                )
            }
        ),
        "table_whitelist": sorted(
            {table_id for pack in packs for table_id in pack.table_context_ids}
        ),
        "prompt_version": prompt_version,
        "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "routing_version": decision.routing_policy_version,
        "model_tier": decision.model_tier.value,
        "model": decision.model_name,
        "thinking": decision.thinking_mode.value,
        "reasoning_effort": decision.reasoning_effort,
        "route_class": route_class,
        "configured_max_output_tokens": decision.max_output_tokens,
        "serialized_input_tokens": serialized,
        "worst_case_json_tokens": worst_case,
        "input_feasible": serialized < 45_000,
        "output_feasible": worst_case < 6_000,
        "request_sha256": canonical_request_payload_hash(request),
        "cache_key": cache_key,
        "messages": messages,
        "tail_batch_reason": (
            "fewer_than_six_local_section_targets"
            if len(packs) < 6
            else ("below_preferred_input_floor" if serialized < 12_000 else None)
        ),
        "candidate_validation_contract": {
            "stable_semantic_candidate_id": True,
            "same_id_different_payload": "fail_closed",
            "sample_name_must_be_in_evidence_or_table_header": True,
            "raw_value_must_be_locatable": True,
            "unknown_na_not_a_value": True,
            "field_dictionary": "pu-literature-fields-v1.0",
            "unmapped_is_preserved": True,
            "cas_smiles_requires_verified_source": True,
            "measurement_linkage_issue_preserved": True,
            "claims_secondary_missing_table_not_promoted": True,
        },
    }


def _pack_batches(
    *,
    settings: Settings,
    document_id: str,
    artifacts: dict[str, Any],
    dispositions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    packs = {
        row["context_pack_id"]: CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    }
    profile = artifacts["document_profile"]
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    executor = RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=router,
    )
    grouped: dict[tuple[str, str], list[CandidateContextPack]] = defaultdict(list)
    disposition_by_pack = {row["context_pack_id"]: row for row in dispositions}
    for row in dispositions:
        pack = packs[row["context_pack_id"]]
        for task_family in row["task_families"]:
            grouped[(task_family, _local_section_key(pack, artifacts))].append(pack)
    units: list[dict[str, Any]] = []
    for (task_family, _section), selected in sorted(grouped.items()):
        cursor = 0
        while cursor < len(selected):
            maximum = min(cursor + 10, len(selected))
            candidate = selected[cursor:maximum]
            while candidate:
                route_class = (
                    "semantic_ambiguity"
                    if any(
                        disposition_by_pack[pack.context_pack_id][
                            "inheritance_relation_candidate"
                        ]
                        for pack in candidate
                    )
                    else "local"
                )
                unit = _request_unit(
                    settings=settings,
                    executor=executor,
                    router=router,
                    document_id=document_id,
                    document_type=str(profile["document_type"]),
                    task_family=task_family,
                    packs=candidate,
                    artifacts=artifacts,
                    route_class=route_class,
                )
                if (
                    unit["serialized_input_tokens"] < 45_000
                    and unit["worst_case_json_tokens"] < 6_000
                ):
                    break
                candidate = candidate[:-1]
            if not candidate:
                raise CanaryStage3APlanningError(
                    f"single-pack request exceeds feasibility gate: {document_id}/{task_family}"
                )
            units.append(unit)
            cursor += len(candidate)
    ownership = [target_id for unit in units for target_id in unit["target_ids"]]
    if len(ownership) != len(set(ownership)):
        raise CanaryStage3APlanningError(f"duplicate extraction target owner: {document_id}")
    expected = {
        f"{task}:{row['context_pack_id']}"
        for row in dispositions
        for task in row["task_families"]
    }
    if set(ownership) != expected:
        raise CanaryStage3APlanningError(f"extraction target ownership gap: {document_id}")
    return units


def _completeness_plan(
    *,
    settings: Settings,
    document_id: str,
    artifacts: dict[str, Any],
    dispositions: list[dict[str, Any]],
    table_inventory: list[dict[str, Any]],
) -> dict[str, Any]:
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    executor = RoutedExecutor(
        provider=NoProviderCallsAllowed(),
        policy=policy,
        settings=settings,
        router=router,
    )
    packs = {
        row["context_pack_id"]: CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    }
    ctx = _build_validation_context(document_id, artifacts)
    table_by_id = {row["table_id"]: row for row in table_inventory}
    provider_units: list[dict[str, Any]] = []
    python_units: list[dict[str, Any]] = []
    for row in dispositions:
        pack_id = row["context_pack_id"]
        if not row["task_families"]:
            terminal = {
                "secondary_context_only": "excluded_secondary",
                "excluded_claim_reference_background": (
                    "excluded_claim"
                    if ChunkCategory.CLAIMS_ONLY.value in row["categories"]
                    else "excluded_secondary"
                ),
                "no_pu_fact_expected": "no_fact_expected",
            }.get(row["disposition"], "context_only")
            python_units.append(
                {
                    "context_pack_id": pack_id,
                    "mode": "python_deterministic",
                    "terminal_disposition": terminal,
                    "evidence_ids": row["evidence_ids"],
                }
            )
            continue
        ambiguity_reasons = []
        if row["stage2_context_unresolved"]:
            ambiguity_reasons.append("ambiguous_stage2_context")
        if row["inheritance_relation_candidate"]:
            ambiguity_reasons.append("patent_inheritance_relation_candidate")
        if any(
            table_by_id.get(table_id, {}).get("review_required")
            or table_by_id.get(table_id, {}).get("extraction_eligibility")
            in {"table_structure_unresolved", "unresolved_table_cell"}
            for table_id in row["table_context_ids"]
        ):
            ambiguity_reasons.append("table_structure_or_header_ambiguity")
        if not ambiguity_reasons:
            python_units.append(
                {
                    "context_pack_id": pack_id,
                    "mode": "python_coverage_after_extraction",
                    "terminal_disposition_contract": [
                        "covered_by_candidate",
                        "unsupported_field",
                        "unresolved_table_cell",
                        "unresolved_for_review",
                        "context_only",
                        "no_fact_expected",
                    ],
                    "completeness_derived_issues_are_inputs": False,
                    "requires_new_provider_proposal_if_python_coverage_fails": True,
                }
            )
            continue
        pack = packs[pack_id]
        payload = _request_payload([pack], artifacts, ctx)
        payload.update(
            {
                "audit_policy": "stage3a-completeness-local-v1",
                "target_evidence_ids": sorted(pack.evidence_ids),
                "base_candidate_snapshot": "BOUND_AFTER_EXTRACTION_WAVE",
                "completeness_derived_issues": [],
                "ambiguity_reasons": ambiguity_reasons,
                "allowed_evidence_dispositions": [
                    "covered_by_candidate",
                    "excluded_secondary",
                    "excluded_claim",
                    "context_only",
                    "unsupported_field",
                    "unresolved_table_cell",
                    "unresolved_for_review",
                    "no_fact_expected",
                ],
            }
        )
        messages = [
            {
                "role": "system",
                "content": _load_prompt(settings.project_root, "completeness_audit"),
            },
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        context = TaskContext(
            task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
            document_id=document_id,
            document_type=str(artifacts["document_profile"]["document_type"]),
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.MEDIUM,
            input_token_estimate=pack.token_estimate,
            has_ambiguous_fields=True,
            has_cross_table_context=bool(pack.table_context_ids),
            metadata={"stage3a_route_class": "semantic_ambiguity"},
        )
        decision = router.route(context)
        request = build_provider_request(
            decision,
            _with_response_schema(messages, CompletenessAuditResponse),
        )
        serialized = estimate_serialized_request_tokens(request)
        worst_case = min(5_900, 450 + min(15, len(pack.evidence_ids)) * 340)
        unit_id = "S3A-AUDIT-" + hashlib.sha256(
            f"{document_id}|{pack_id}|{'|'.join(sorted(pack.evidence_ids))}".encode()
        ).hexdigest()[:20].upper()
        provider_units.append(
            {
                "execution_id": unit_id,
                "unit_kind": "conditional_completeness_audit",
                "provider_ready": False,
                "provider_ready_blocker": "requires immutable post-extraction candidate projection",
                "document_id": document_id,
                "context_pack_id": pack_id,
                "target_evidence_ids": sorted(pack.evidence_ids),
                "evidence_whitelist": sorted(
                    ctx.pack_evidence[pack_id] | ctx.adjacent_pack_evidence[pack_id]
                ),
                "table_whitelist": sorted(pack.table_context_ids),
                "ambiguity_reasons": ambiguity_reasons,
                "dependency_template_sha256": _payload_sha(
                    {
                        "pack": pack.model_dump(mode="json"),
                        "evidence": sorted(pack.evidence_ids),
                        "tables": sorted(pack.table_context_ids),
                        "base_candidate_snapshot": "BOUND_AFTER_EXTRACTION_WAVE",
                    }
                ),
                "request_template_sha256": canonical_request_payload_hash(request),
                "cache_key_template": executor.resolve_cache_key(
                    context=context,
                    messages=messages,
                    prompt_version=COMPLETENESS_PROMPT_VERSION,
                    schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                ),
                "prompt_version": COMPLETENESS_PROMPT_VERSION,
                "schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                "routing_version": decision.routing_policy_version,
                "model_tier": decision.model_tier.value,
                "model": decision.model_name,
                "thinking": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "serialized_input_tokens_upper_bound": serialized,
                "worst_case_json_tokens": worst_case,
                "input_feasible": serialized < 45_000,
                "output_feasible": worst_case < 6_000,
                "same_wave_completeness_feedback_as_input": False,
            }
        )
    evidence_occurrences: dict[str, list[dict[str, Any]]] = defaultdict(list)
    table_evidence = {
        row["table_id"]: row["data_cell_evidence_ids"] for row in table_inventory
    }
    for row in dispositions:
        evidence_ids = set(row["evidence_ids"])
        for table_id in row["table_context_ids"]:
            evidence_ids.update(table_evidence.get(table_id, []))
        for evidence_id in evidence_ids:
            evidence_occurrences[evidence_id].append(row)
    all_evidence_ids = {
        str(row["evidence_id"]) for row in _evidence_index(artifacts)
    } | set(evidence_occurrences)
    evidence_coverage_plan: list[dict[str, Any]] = []
    priority = {
        "ambiguous_stage2_context": 0,
        "primary_table_extraction_candidate": 1,
        "primary_extraction_candidate": 2,
        "secondary_context_only": 3,
        "excluded_claim_reference_background": 4,
        "no_pu_fact_expected": 5,
    }
    for evidence_id in sorted(all_evidence_ids):
        occurrences = sorted(
            evidence_occurrences.get(evidence_id, []),
            key=lambda row: (
                priority.get(str(row["disposition"]), 99),
                int(row["pack_index"]),
                str(row["context_pack_id"]),
            ),
        )
        owner = occurrences[0] if occurrences else None
        if owner is None:
            terminal = "unresolved_for_review"
            reason = "stage2_evidence_not_owned_by_any_context_pack"
        elif owner["task_families"]:
            terminal = "unresolved_for_review"
            reason = "safe_initial_terminal_pending_extraction_and_reconciliation"
        elif owner["disposition"] == "excluded_claim_reference_background":
            terminal = (
                "excluded_claim"
                if ChunkCategory.CLAIMS_ONLY.value in owner["categories"]
                else "excluded_secondary"
            )
            reason = "deterministic_source_scope_exclusion"
        elif owner["disposition"] == "secondary_context_only":
            terminal = "excluded_secondary"
            reason = "deterministic_secondary_scope"
        elif owner["disposition"] == "no_pu_fact_expected":
            terminal = "no_fact_expected"
            reason = "deterministic_no_fact_scope"
        else:
            terminal = "context_only"
            reason = "deterministic_context_scope"
        evidence_coverage_plan.append(
            {
                "evidence_id": evidence_id,
                "owner_context_pack_id": (
                    owner["context_pack_id"] if owner is not None else None
                ),
                "supporting_context_pack_ids": sorted(
                    str(row["context_pack_id"]) for row in occurrences[1:]
                ),
                "initial_terminal_disposition": terminal,
                "planning_reason": reason,
                "final_reconciliation_may_replace_initial_terminal": bool(
                    owner is not None and owner["task_families"]
                ),
                "allowed_final_dispositions": [
                    "covered_by_candidate",
                    "excluded_secondary",
                    "excluded_claim",
                    "context_only",
                    "unsupported_field",
                    "unresolved_table_cell",
                    "unresolved_for_review",
                    "no_fact_expected",
                ],
            }
        )
    if len(evidence_coverage_plan) != len(
        {row["evidence_id"] for row in evidence_coverage_plan}
    ):
        raise CanaryStage3APlanningError(
            f"evidence planning disposition collision: {document_id}"
        )
    return {
        "version": "stage3a-completeness-local-v1",
        "document_id": document_id,
        "base_candidate_snapshot_available": False,
        "provider_ready": False,
        "execution_boundary": (
            "Extraction wave may be approved from this plan. Completeness provider requests "
            "require a zero-call post-extraction snapshot replan before execution."
        ),
        "python_units": python_units,
        "conditional_provider_units": provider_units,
        "evidence_coverage_plan": evidence_coverage_plan,
        "evidence_coverage_count": len(evidence_coverage_plan),
        "unique_initial_terminal_disposition_per_evidence": True,
        "evidence_terminal_dispositions": [
            "covered_by_candidate",
            "excluded_secondary",
            "excluded_claim",
            "context_only",
            "unsupported_field",
            "unresolved_table_cell",
            "unresolved_for_review",
            "no_fact_expected",
        ],
        "missed_evidence_target": 0,
        "guess_candidate_to_clear_coverage": False,
    }


def _budget(
    document_id: str,
    extraction_units: list[dict[str, Any]],
    completeness: dict[str, Any],
) -> dict[str, Any]:
    audit_units = completeness["conditional_provider_units"]
    extraction_calls = len(extraction_units)
    audit_calls = len(audit_units)
    structured_repair = max(1, math.ceil((extraction_calls + audit_calls) * 0.10))
    transport_reserve = max(3, math.ceil((extraction_calls + audit_calls) * 0.08))
    extraction_input = sum(int(row["serialized_input_tokens"]) for row in extraction_units)
    audit_input = sum(int(row["serialized_input_tokens_upper_bound"]) for row in audit_units)
    exact_input = extraction_input + audit_input
    repair_input = math.ceil(exact_input * 0.12)
    transport_input = math.ceil(exact_input * 0.10)
    planned_input = math.ceil(exact_input * 1.35) + repair_input + transport_input
    extraction_output = sum(int(row["worst_case_json_tokens"]) for row in extraction_units)
    audit_output = sum(int(row["worst_case_json_tokens"]) for row in audit_units)
    exact_output = extraction_output + audit_output
    repair_output = structured_repair * 6_000
    transport_output = transport_reserve * 6_000
    planned_output = math.ceil(exact_output * 1.50) + repair_output + transport_output
    calls = extraction_calls + audit_calls + structured_repair + transport_reserve
    sunk = BASELINE[document_id]
    return {
        "version": "canary-stage3a-budget-r1",
        "document_id": document_id,
        "stage3a_incremental": {
            "extraction_formal_calls": extraction_calls,
            "conditional_completeness_audit_calls": audit_calls,
            "structured_repair_reserve_calls": structured_repair,
            "transport_reserve_calls": transport_reserve,
            "max_billable_calls": calls,
            "exact_serialized_input_tokens": exact_input,
            "billed_input_planning_1_35x": math.ceil(exact_input * 1.35),
            "repair_input_reserve": repair_input,
            "transport_input_reserve": transport_input,
            "max_input_tokens": planned_input,
            "worst_case_json_tokens": exact_output,
            "output_planning_1_50x": math.ceil(exact_output * 1.50),
            "repair_output_reserve": repair_output,
            "transport_output_reserve": transport_output,
            "max_output_tokens": planned_output,
        },
        "r1_r2_sunk_usage": sunk,
        "suggested_document_cumulative_hard_cap": {
            "billable_calls": sunk["billable_calls"] + calls,
            "input_tokens": sunk["input_tokens"] + planned_input,
            "output_tokens": sunk["output_tokens"] + planned_output,
        },
        "stage2_unused_budget_carried_forward": False,
        "transport_reserve_scope": "network_errors_only",
        "structured_repair_per_unit_max": 1,
        "completeness_calls_require_post_extraction_approval": True,
    }


def _document_plan(
    settings: Settings,
    document_id: str,
    artifacts: dict[str, Any],
    frozen: dict[str, Any],
    handoff: list[dict[str, Any]],
) -> dict[str, Any]:
    table_inventory = _table_inventory(artifacts, document_id)
    dispositions = _pack_dispositions(
        document_id=document_id,
        artifacts=artifacts,
        table_inventory=table_inventory,
        handoff=handoff,
    )
    extraction_units = _pack_batches(
        settings=settings,
        document_id=document_id,
        artifacts=artifacts,
        dispositions=dispositions,
    )
    completeness = _completeness_plan(
        settings=settings,
        document_id=document_id,
        artifacts=artifacts,
        dispositions=dispositions,
        table_inventory=table_inventory,
    )
    budget = _budget(document_id, extraction_units, completeness)
    snapshot = {
        "version": VERSION,
        "document_id": document_id,
        "stage2_frozen": frozen,
        "field_dictionary_version": "pu-literature-fields-v1.0",
        "locator_version": artifacts["document_profile"].get("locator_version"),
        "stage3a_schema_version": LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
        "candidate_id_contract": {
            "inputs": [
                "document_id",
                "candidate_type",
                "evidence_identity",
                "canonical_field_code_or_raw_field",
                "sample_identity",
                "value_unit_identity",
            ],
            "same_id_same_payload": "deterministic_deduplicate",
            "same_id_different_payload": "fail_closed",
        },
    }
    feasibility = {
        "version": "canary-stage3a-output-feasibility-r1",
        "document_id": document_id,
        "all_extraction_provider_ready": all(
            row["input_feasible"] and row["output_feasible"] for row in extraction_units
        ),
        "completeness_provider_ready": False,
        "maximum_serialized_input_tokens": max(
            (int(row["serialized_input_tokens"]) for row in extraction_units),
            default=0,
        ),
        "average_serialized_input_tokens": round(
            sum(int(row["serialized_input_tokens"]) for row in extraction_units)
            / max(1, len(extraction_units)),
            2,
        ),
        "maximum_worst_case_json_tokens": max(
            (int(row["worst_case_json_tokens"]) for row in extraction_units),
            default=0,
        ),
        "hard_input_limit": 45_000,
        "hard_output_limit": 6_000,
        "units": [
            {
                "execution_id": row["execution_id"],
                "serialized_input_tokens": row["serialized_input_tokens"],
                "worst_case_json_tokens": row["worst_case_json_tokens"],
                "input_feasible": row["input_feasible"],
                "output_feasible": row["output_feasible"],
            }
            for row in extraction_units
        ],
        "conditional_completeness_units": [
            {
                "execution_id": row["execution_id"],
                "provider_ready": False,
                "serialized_input_tokens_upper_bound": row[
                    "serialized_input_tokens_upper_bound"
                ],
                "worst_case_json_tokens": row["worst_case_json_tokens"],
                "input_feasible": row["input_feasible"],
                "output_feasible": row["output_feasible"],
            }
            for row in completeness["conditional_provider_units"]
        ],
    }
    predicted_candidates = sum(
        len(row["target_ids"])
        * {
            "sample_formulation": 4,
            "procedure": 4,
            "test_method": 2,
            "measurement": 5,
        }[row["task_family"]]
        for row in extraction_units
    )
    estimated_review = sum(
        1
        for row in dispositions
        if row["stage2_context_unresolved"] or row["disposition"] == "ambiguous_stage2_context"
    ) + sum(
        1 for row in table_inventory if row["extraction_eligibility"] != "eligible"
    )
    return {
        "snapshot": snapshot,
        "dispositions": dispositions,
        "table_inventory": table_inventory,
        "extraction_units": extraction_units,
        "completeness": completeness,
        "feasibility": feasibility,
        "budget": budget,
        "summary": {
            "document_id": document_id,
            "context_packs": len(dispositions),
            "context_dispositions": dict(Counter(row["disposition"] for row in dispositions)),
            "tables": len(table_inventory),
            "table_dispositions": dict(
                Counter(row["extraction_eligibility"] for row in table_inventory)
            ),
            "extraction_batches": len(extraction_units),
            "extraction_task_distribution": dict(
                Counter(row["task_family"] for row in extraction_units)
            ),
            "route_distribution": dict(
                Counter(f"{row['model_tier']}/{row['thinking']}" for row in extraction_units)
            ),
            "python_completeness_units": len(completeness["python_units"]),
            "conditional_completeness_units": len(
                completeness["conditional_provider_units"]
            ),
            "predicted_candidate_upper_estimate": predicted_candidates,
            "estimated_human_review_rows": estimated_review,
            "provider_calls_during_planning": 0,
        },
    }


def _plan_payload(settings: Settings) -> dict[str, Any]:
    frozen, loaded = _freeze_stage2(settings)
    handoff = _stage2_unresolved_handoff(settings)
    documents = {
        document_id: _document_plan(
            settings,
            document_id,
            loaded[document_id],
            frozen[document_id],
            handoff,
        )
        for document_id in DOCUMENT_ORDER
    }
    extraction_units = [
        unit
        for document_id in DOCUMENT_ORDER
        for unit in documents[document_id]["extraction_units"]
    ]
    completeness_units = [
        unit
        for document_id in DOCUMENT_ORDER
        for unit in documents[document_id]["completeness"]["conditional_provider_units"]
    ]
    budgets = [documents[document_id]["budget"] for document_id in DOCUMENT_ORDER]
    incremental = {
        "billable_calls": sum(
            int(row["stage3a_incremental"]["max_billable_calls"]) for row in budgets
        ),
        "input_tokens": sum(
            int(row["stage3a_incremental"]["max_input_tokens"]) for row in budgets
        ),
        "output_tokens": sum(
            int(row["stage3a_incremental"]["max_output_tokens"]) for row in budgets
        ),
    }
    budget = {
        "version": "canary-stage3a-aggregate-budget-r1",
        "r1_r2_sunk_usage": AGGREGATE_BASELINE,
        "stage3a_incremental_hard_cap_proposal": incremental,
        "canary_cumulative_hard_cap_proposal": {
            key: AGGREGATE_BASELINE[key] + incremental[key] for key in incremental
        },
        "per_document": {
            row["document_id"]: row["suggested_document_cumulative_hard_cap"]
            for row in budgets
        },
        "stage2_unused_budget_carried_forward": False,
        "completeness_calls_conditionally_reserved_not_authorized": True,
        "provider_calls_during_planning": 0,
    }
    execution = {
        "version": VERSION,
        "document_order": list(DOCUMENT_ORDER),
        "stage2_frozen_aggregate": frozen["aggregate"],
        "extraction_provider_ready": True,
        "completeness_provider_ready": False,
        "extraction_units": extraction_units,
        "conditional_completeness_units": completeness_units,
        "execution_id_set_sha256": _payload_sha(
            sorted(
                [row["execution_id"] for row in extraction_units]
                + [row["execution_id"] for row in completeness_units]
            )
        ),
        "request_set_sha256": _payload_sha(
            sorted(row["request_sha256"] for row in extraction_units)
        ),
        "cache_key_set_sha256": _payload_sha(
            sorted(row["cache_key"] for row in extraction_units)
        ),
        "provider_calls_during_planning": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "pro_high_calls": 0,
    }
    return {
        "frozen": frozen,
        "handoff": handoff,
        "documents": documents,
        "execution": execution,
        "budget": budget,
    }


def _stability_projection(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "input_snapshot_sha256": {
            document_id: _payload_sha(payload["documents"][document_id]["snapshot"])
            for document_id in DOCUMENT_ORDER
        },
        "context_disposition_sha256": {
            document_id: _payload_sha(payload["documents"][document_id]["dispositions"])
            for document_id in DOCUMENT_ORDER
        },
        "table_inventory_sha256": {
            document_id: _payload_sha(payload["documents"][document_id]["table_inventory"])
            for document_id in DOCUMENT_ORDER
        },
        "execution_id_set_sha256": payload["execution"]["execution_id_set_sha256"],
        "request_set_sha256": payload["execution"]["request_set_sha256"],
        "cache_key_set_sha256": payload["execution"]["cache_key_set_sha256"],
        "exact_token_sha256": _payload_sha(
            [
                (
                    row["execution_id"],
                    row["serialized_input_tokens"],
                    row["worst_case_json_tokens"],
                )
                for row in payload["execution"]["extraction_units"]
            ]
        ),
        "completeness_dependency_sha256": _payload_sha(
            [
                (row["execution_id"], row["dependency_template_sha256"])
                for row in payload["execution"]["conditional_completeness_units"]
            ]
        ),
        "budget_proposal_sha256": _payload_sha(payload["budget"]),
        "stage2_ledger_sha256": payload["frozen"]["aggregate"][
            "stage2_aggregate_ledger_sha256"
        ],
        "stage2_resume_sha256": payload["frozen"]["aggregate"][
            "stage2_resume_proof_sha256"
        ],
    }


def plan(*, output_root: Path | None = None) -> dict[str, Any]:
    settings = Settings(project_root=_root())
    if list(settings.project_root.glob("data/real_data/literature/**/run.lock")):
        raise CanaryStage3APlanningError("run.lock present")
    runs = [_plan_payload(settings) for _ in range(3)]
    stability_runs = [_stability_projection(payload) for payload in runs]
    if not all(row == stability_runs[0] for row in stability_runs[1:]):
        raise CanaryStage3APlanningError("three zero-call replans are not byte-stable")
    payload = runs[0]
    root = output_root or _output_root(settings)
    for document_id in DOCUMENT_ORDER:
        document_root = root / document_id
        document = payload["documents"][document_id]
        _write_once(document_root / "stage3a_input_snapshot_manifest.json", document["snapshot"])
        _write_once_jsonl(
            document_root / "stage3a_context_pack_dispositions.jsonl",
            document["dispositions"],
        )
        _write_once_jsonl(
            document_root / "stage3a_table_inventory.jsonl",
            document["table_inventory"],
        )
        _write_once_jsonl(
            document_root / "stage3a_extraction_batches.jsonl",
            document["extraction_units"],
        )
        _write_once(
            document_root / "stage3a_completeness_plan.json",
            document["completeness"],
        )
        _write_once(
            document_root / "stage3a_output_feasibility.json",
            document["feasibility"],
        )
        _write_once(document_root / "stage3a_budget_proposal.json", document["budget"])
        document_replan_payloads = [
            {
                "snapshot": run["documents"][document_id]["snapshot"],
                "dispositions": run["documents"][document_id]["dispositions"],
                "table_inventory": run["documents"][document_id]["table_inventory"],
                "extraction_units": run["documents"][document_id]["extraction_units"],
                "completeness": run["documents"][document_id]["completeness"],
                "feasibility": run["documents"][document_id]["feasibility"],
                "budget": run["documents"][document_id]["budget"],
            }
            for run in runs
        ]
        document_stability = {
            "version": "canary-stage3a-document-stability-r1",
            "document_id": document_id,
            "stable": True,
            "three_replan_sha256": [
                _payload_sha(replan_payload) for replan_payload in document_replan_payloads
            ],
            "projection": stability_runs[0],
            "provider_calls": 0,
        }
        _write_once(
            document_root / "stage3a_stability_proof.json",
            document_stability,
        )
    _write_once(root / "canary_stage3a_execution_plan.json", payload["execution"])
    _write_once(root / "canary_stage3a_budget_proposal.json", payload["budget"])
    _write_once_jsonl(
        root / "canary_stage3a_document_summary.jsonl",
        [payload["documents"][document_id]["summary"] for document_id in DOCUMENT_ORDER],
    )
    _write_once_jsonl(root / "stage2_unresolved_handoff.jsonl", payload["handoff"])
    stability = {
        "version": "canary-stage3a-stability-proof-r1",
        "stable": True,
        "runs": stability_runs,
        "run_payload_sha256": [_payload_sha(row) for row in stability_runs],
        "provider_calls": 0,
        "stage2_unchanged": True,
        "ledger_unchanged": True,
        "routing_unchanged": True,
        "artifact_sha256_unchanged": True,
    }
    _write_once(root / "canary_stage3a_stability_proof.json", stability)
    return {
        "version": VERSION,
        "status": "planned_zero_call",
        "output_root": root.as_posix(),
        "execution_plan_sha256": _sha(root / "canary_stage3a_execution_plan.json"),
        "budget_proposal_sha256": _sha(root / "canary_stage3a_budget_proposal.json"),
        "stability_proof_sha256": _sha(root / "canary_stage3a_stability_proof.json"),
        "handoff_sha256": _sha(root / "stage2_unresolved_handoff.jsonl"),
        "documents": [
            payload["documents"][document_id]["summary"]
            for document_id in DOCUMENT_ORDER
        ],
        "budget": payload["budget"],
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "completeness_provider_ready": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path)
    args = parser.parse_args()
    try:
        result = plan(output_root=args.output_root)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
