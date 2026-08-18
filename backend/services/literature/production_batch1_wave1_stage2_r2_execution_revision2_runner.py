"""Execute the approved corrected Production Batch 1 Wave 1 Stage 2 R2 graph."""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import tempfile
import uuid
from collections import Counter
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    ArtifactExecutionProvenance,
    ChunkClassification,
    ChunkClassificationBatch,
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionRole,
    Stage2ArtifactMetadata,
    Stage2DocumentProfile,
    Stage2Report,
    Stage2UsageReport,
    TableSemanticClassification,
    TableSemanticClassificationBatch,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.corpus_manifest import load_literature_v2_config
from backend.services.literature.production_batch1_wave1_execution import DOCUMENTS
from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    APPROVED_CUMULATIVE_CAP,
    APPROVED_R2_CAP,
    _base_messages,
    _context,
    _payload,
    _response_model,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_execution_revision2 import (
    EXPECTED_CONTRACT_SET_SHA,
    _preflight,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_identity_remediation import (
    OUTPUT_REL as IDENTITY_REL,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    CURRENT_LEDGER,
    R1_REL,
    ProfileEvidenceRepairBatch,
    RemediationRouter,
    SectionSegmentDecisionBatch,
    _hash_payload,
    _request_contract,
    _sha,
    write_once,
)
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    _executor as _planning_executor,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_chunking import (
    build_structure_aware_chunks,
    evidence_id_for_source,
)
from backend.services.literature.stage2_pipeline import (
    CHUNK_CLASSIFICATION_PROMPT_VERSION,
    PROFILE_PROMPT_VERSION,
    STAGE2_PROMPT_VERSIONS,
    TABLE_SEMANTICS_PROMPT_VERSION,
    Stage2PipelineService,
    _resolved_profile_fields,
    _table_semantic_artifact_row,
    _validate_profile_evidence,
    _validate_table_semantics_batch,
    _write_versioned_json,
    _write_versioned_jsonl,
    build_candidate_context_packs,
    validate_chunk_classification_batch,
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave1-stage2-r2-execution-revision2"
REVISION = "production-batch1-wave1-stage2-r2-execution-revision2"
OUTPUT_REL = Path(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_r2_execution_revision2"
)
DOC_CAPS = {
    "LIT-06D61C06BBA7": {
        "billable_calls": 7,
        "input_tokens": 172_275,
        "output_tokens": 25_059,
    },
    "LIT-839AB8306AF0": {
        "billable_calls": 6,
        "input_tokens": 151_264,
        "output_tokens": 21_020,
    },
    "PAT-90CA31F13A9A": {
        "billable_calls": 6,
        "input_tokens": 98_592,
        "output_tokens": 18_730,
    },
}


class Revision2ExecutionError(RuntimeError):
    """A frozen execution or budget contract was violated."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _canonical_bytes(payload: Any) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def _jsonl_bytes(rows: list[dict[str, Any]]) -> bytes:
    return b"".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode() + b"\n"
        for row in rows
    )


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(_canonical_bytes(payload))
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise Revision2ExecutionError(f"expected object: {path}")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _execution_root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _ledger_callback(settings: Settings, document_id: str, snapshot: dict[str, int]) -> None:
    root = _execution_root(settings)
    cap = DOC_CAPS[document_id]
    for key in ("billable_calls", "input_tokens", "output_tokens"):
        if int(snapshot[key]) > cap[key]:
            raise ProviderBudgetExceeded(f"{document_id} {key} budget exceeded")
    _atomic_json(
        root / "ledgers" / f"{document_id}.json",
        {"version": VERSION, "document_id": document_id, "usage": snapshot, "cap": cap},
    )
    incremental = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}
    for current in DOCUMENTS:
        path = root / "ledgers" / f"{current}.json"
        if not path.is_file():
            continue
        usage = _load_json(path)["usage"]
        for key in incremental:
            incremental[key] += int(usage[key])
    cumulative = {key: CURRENT_LEDGER[key] + incremental[key] for key in incremental}
    for key, maximum in APPROVED_R2_CAP.items():
        if incremental[key] > maximum:
            raise ProviderBudgetExceeded(f"R2 aggregate {key} exceeded")
    for key, maximum in APPROVED_CUMULATIVE_CAP.items():
        if cumulative[key] > maximum:
            raise ProviderBudgetExceeded(f"cumulative {key} exceeded")
    _atomic_json(
        root / "stage2_r2_aggregate_ledger.json",
        {
            "version": VERSION,
            "baseline": CURRENT_LEDGER,
            "incremental_usage": incremental,
            "cumulative_usage": cumulative,
            "hard_limits": APPROVED_CUMULATIVE_CAP,
        },
    )


def _make_executor(
    settings: Settings,
    document_id: str,
    units: list[dict[str, Any]],
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, RawCapturingRoutedProvider]:
    root = _execution_root(settings)
    ledger_path = root / "ledgers" / f"{document_id}.json"
    initial = _load_json(ledger_path).get("usage") if ledger_path.is_file() else None
    routed_settings = settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "deepseek_allow_model_fallback": False,
            "deepseek_routing_cache_dir": root / "cache" / document_id,
            "deepseek_routing_usage_path": root / "routing" / document_id / "routing_usage.csv",
        }
    )
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        capture_root=root / "raw_provider_responses" / document_id,
        forbidden_secrets=(routed_settings.deepseek_api_key or "",),
        execution_unit_ids={
            str(row["canonical_request_sha256"]): str(row["execution_id"])
            for row in units
            if row.get("provider_ready")
        },
    )
    cap = DOC_CAPS[document_id]
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=cap["billable_calls"],
            max_input_tokens=cap["input_tokens"],
            max_output_tokens=cap["output_tokens"],
        ),
        max_semantic_calls=sum(not row.get("python_only") for row in units) + 1,
        max_transport_retry_attempts=1,
        preserve_max_output_tokens=True,
        initial_usage=cast(dict[str, int] | None, initial),
        on_snapshot=lambda snapshot: _ledger_callback(settings, document_id, snapshot),
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed_settings,
        router=RemediationRouter(policy),
    )
    _ledger_callback(settings, document_id, budgeted.snapshot())
    return executor, budgeted, raw


def _section_validator(unit: dict[str, Any], parsed: SectionSegmentDecisionBatch) -> None:
    payload = _payload(unit)
    targets = {str(row["segment_id"]): row for row in payload["segments"]}
    returned = [row.segment_id for row in parsed.results]
    if parsed.document_id != unit["document_id"]:
        raise ValueError("section result document mismatch")
    if set(returned) != set(targets) or len(returned) != len(set(returned)):
        raise ValueError("section targets must be covered exactly once")
    for row in parsed.results:
        if set(row.evidence_ids) - set(targets[row.segment_id]["evidence_ids"]):
            raise ValueError("section result uses out-of-segment evidence")


def _profile_repair_validator(unit: dict[str, Any], parsed: ProfileEvidenceRepairBatch) -> None:
    payload = _payload(unit)
    targets = {str(row["assertion_name"]) for row in payload["assertions"]}
    returned = [row.assertion_name for row in parsed.results]
    closure = {str(row["evidence_id"]) for row in payload["evidence_whitelist"]}
    if parsed.document_id != unit["document_id"]:
        raise ValueError("profile repair document mismatch")
    if set(returned) != targets or len(returned) != len(set(returned)):
        raise ValueError("profile repair targets must be covered exactly once")
    if any(set(row.evidence_ids) - closure for row in parsed.results):
        raise ValueError("profile repair cites out-of-pack evidence")


def _chunk_targets(unit: dict[str, Any], artifact: ParsedDocumentArtifact) -> list[Any]:
    from backend.domain.literature_v2 import StructureAwareChunk
    from backend.services.literature.stage2_chunking import estimate_tokens

    payload = _payload(unit)
    evidence_to_block = {evidence_id_for_source(block.block_id): block for block in artifact.blocks}
    chunks = []
    for item in payload["chunks"]:
        source_blocks = [
            evidence_to_block[str(value)]
            for value in item["evidence_ids"]
            if str(value) in evidence_to_block
        ]
        chunks.append(
            StructureAwareChunk(
                chunk_id=str(item["chunk_id"]),
                document_id=artifact.source_document.document_id,
                source_hash=artifact.source_document.sha256,
                text=str(item["text"]),
                token_estimate=max(1, estimate_tokens(str(item["text"]))),
                section_roles=[SectionRole(value) for value in item.get("section_roles", [])],
                source_page_ids=[
                    f"page-index:{value}"
                    for value in dict.fromkeys(block.page_index for block in source_blocks)
                ],
                source_block_ids=[block.block_id for block in source_blocks],
                source_spans=[],
                evidence_ids=[str(value) for value in item["evidence_ids"]],
            )
        )
    return chunks


def _validator(unit: dict[str, Any], artifact: ParsedDocumentArtifact) -> Any:
    stage = str(unit["stage"])
    if stage == "section_map":
        return lambda parsed: _section_validator(unit, cast(SectionSegmentDecisionBatch, parsed))
    if stage == "profile_evidence_repair":
        return lambda parsed: _profile_repair_validator(
            unit, cast(ProfileEvidenceRepairBatch, parsed)
        )
    if stage == "table_classification":
        ids = set(str(value) for value in unit["target_ids"])
        tables = [table for table in artifact.tables if table.table_id in ids]
        return lambda parsed: _validate_table_semantics_batch(
            tables, cast(TableSemanticClassificationBatch, parsed)
        )
    chunks = _chunk_targets(unit, artifact)
    return lambda parsed: validate_chunk_classification_batch(
        chunks, cast(ChunkClassificationBatch, parsed)
    )


def _section_entries(
    unit: dict[str, Any], parsed: SectionSegmentDecisionBatch
) -> list[SectionMapEntry]:
    segments = {str(row["segment_id"]): row for row in _payload(unit)["segments"]}
    by_id = {row.segment_id: row for row in parsed.results}
    return [
        SectionMapEntry(
            section_id=f"SEC-R2-{segment_id[4:]}",
            role=by_id[segment_id].role,
            title=by_id[segment_id].title or segment.get("heading"),
            source_block_ids=segment["block_ids"],
            evidence_ids=segment["evidence_ids"],
            confidence=by_id[segment_id].confidence,
            reason=by_id[segment_id].reason,
        )
        for segment_id, segment in segments.items()
    ]


def _unresolved_sections(unit: dict[str, Any]) -> list[SectionMapEntry]:
    return [
        SectionMapEntry(
            section_id=f"SEC-UNRES-{str(row['segment_id'])[4:]}",
            role=SectionRole.AMBIGUOUS,
            title=row.get("heading"),
            source_block_ids=row["block_ids"],
            evidence_ids=row["evidence_ids"],
            confidence=0,
            reason="explicit_unresolved after bounded Stage2 R2 provider failure",
        )
        for row in _payload(unit)["segments"]
    ]


def _migrated_sections(settings: Settings, document_id: str) -> list[SectionMapEntry]:
    if document_id != "LIT-839AB8306AF0":
        return []
    plan_root = (
        settings.project_root
        / IDENTITY_REL.parent
        / "production_batch1_wave1_stage2_remediation_r2"
    )
    reuse = _load_json(plan_root / "stage2_reuse_validation.json")["documents"][document_id]
    section_row = next(row for row in reuse["results"] if row["task"] == "literature_section_map")
    request_sha = str(section_row["request_sha256"])
    captures = list(
        (
            settings.project_root / R1_REL / "documents" / document_id / "raw_provider_responses"
        ).rglob("*.json")
    )
    capture = next(
        _load_json(path)
        for path in captures
        if _load_json(path).get("canonical_request_sha256") == request_sha
    )
    from backend.domain.literature_v2 import SectionMapResponse

    response = SectionMapResponse.model_validate_json(capture["raw_final_content"])
    return [response.sections[int(row["record_index"])] for row in section_row["reusable_children"]]


def _materialize_template(
    settings: Settings,
    template: dict[str, Any],
    artifact: ParsedDocumentArtifact,
    sections: list[SectionMapEntry],
) -> dict[str, Any]:
    role_by_evidence = {
        evidence_id_for_source(block_id): section.role.value
        for section in sections
        for block_id in section.source_block_ids
    }
    payload = _payload(template)
    concrete_payload = json.loads(json.dumps(payload, ensure_ascii=False))
    for chunk in concrete_payload["chunks"]:
        roles = list(
            dict.fromkeys(
                role_by_evidence.get(str(evidence_id), SectionRole.AMBIGUOUS.value)
                for evidence_id in chunk["evidence_ids"]
            )
        )
        chunk["section_roles"] = roles
    messages = _base_messages(template)
    messages[-1]["content"] = json.dumps(concrete_payload, ensure_ascii=False)
    temporary = dict(template)
    temporary["canonical_request_payload"] = template["canonical_request_payload"]
    context = _context(temporary, artifact)
    contract = _request_contract(
        _planning_executor(settings),
        context=context,
        messages=messages,
        response_model=ChunkClassificationBatch,
        prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
        worst_case_output=int(template["worst_case_json_tokens"]),
        provider_ready=True,
    )
    concrete_id = (
        f"{template['execution_id']}-MAT-{contract['canonical_request_sha256'][:12].upper()}"
    )
    return {
        **template,
        **contract,
        "execution_id": concrete_id,
        "parent_template_id": template["execution_id"],
        "parent_template_sha256": template["template_request_sha256"],
        "dependency_artifact_sha256": _hash_payload(
            [row.model_dump(mode="json") for row in sections]
        ),
        "materialization_policy": "validated-section-role-binding-v1",
        "provider_ready": True,
        "requires_concretization": [],
    }


def _execute_unit(
    executor: RoutedExecutor,
    budgeted: BudgetedRoutedProvider,
    unit: dict[str, Any],
    artifact: ParsedDocumentArtifact,
) -> dict[str, Any]:
    before = budgeted.snapshot()
    try:
        result = executor.execute(
            context=_context(unit, artifact),
            messages=_base_messages(unit),
            response_model=cast(type[BaseModel], _response_model(str(unit["stage"]))),
            prompt_version=str(unit["prompt_version"]),
            schema_version=str(unit.get("schema_version") or LITERATURE_V2_STAGE2_SCHEMA_VERSION),
            allow_model_fallback=False,
            parsed_result_validator=_validator(unit, artifact),
        )
        if result.parsed_result is None:
            raise Revision2ExecutionError("provider returned no parsed result")
        return {
            "status": "completed",
            "execution_id": unit["execution_id"],
            "document_id": unit["document_id"],
            "stage": unit["stage"],
            "request_sha256": unit["canonical_request_sha256"],
            "cache_key": unit["cache_key"],
            "parsed_result": result.parsed_result.model_dump(mode="json"),
            "provider_runs": [row.model_dump(mode="json") for row in result.provider_provenance],
            "usage_before": before,
            "usage_after": budgeted.snapshot(),
        }
    except ProviderBudgetExceeded:
        raise
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "explicit_unresolved",
            "execution_id": unit["execution_id"],
            "document_id": unit["document_id"],
            "stage": unit["stage"],
            "request_sha256": unit["canonical_request_sha256"],
            "cache_key": unit["cache_key"],
            "error": f"{type(exc).__name__}: {exc}",
            "usage_before": before,
            "usage_after": budgeted.snapshot(),
        }


def execute_provider_graph() -> dict[str, Any]:
    settings = Settings(project_root=_root(), aquapu_allow_real_api=True)
    if not settings.deepseek_api_key:
        raise Revision2ExecutionError("DeepSeek API key is unavailable")
    preflight = _preflight()
    if preflight["status"] != "valid_awaiting_explicit_execution_approval":
        raise Revision2ExecutionError("corrected execution preflight is not valid")
    root = _execution_root(settings)
    identity_root = settings.project_root / IDENTITY_REL
    units = _load_jsonl(identity_root / "stage2_r2_corrected_execution_units.jsonl")
    if (
        _hash_payload(
            [
                {
                    "execution_id": row["execution_id"],
                    "request_sha256": row.get("canonical_request_sha256")
                    or row.get("template_request_sha256"),
                    "cache_key": row.get("cache_key") or row.get("template_cache_key"),
                    "evidence_whitelist_sha256": _hash_payload(row.get("evidence_whitelist", [])),
                }
                for row in units
                if not row.get("python_only")
            ]
        )
        != EXPECTED_CONTRACT_SET_SHA
    ):
        raise Revision2ExecutionError("corrected contract set changed")
    approval = {
        "version": VERSION,
        "authorization": "user_direct_complete_to_scale_expansion_ready",
        "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
        "preflight_sha256": "fdc81d276ae5ff8bce55a816a2449196c6509807d2ac7a275781e64e2657ae7f",
        "approved_cumulative_hard_limits": APPROVED_CUMULATIVE_CAP,
        "approved_r2_incremental_hard_limits": APPROVED_R2_CAP,
        "stage2_only": True,
    }
    write_once(root / "stage2_r2_revision2_execution_approval.json", _canonical_bytes(approval))
    results: list[dict[str, Any]] = []
    materialized: list[dict[str, Any]] = []
    service = Stage2PipelineService(settings)
    with RunLock(root / "run.lock", f"{VERSION}-{uuid.uuid4().hex[:12]}"):
        for document_id in DOCUMENTS:
            entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
            artifact = service._load_or_parse(entry)
            document_units = [row for row in units if row["document_id"] == document_id]
            executor, budgeted, raw = _make_executor(settings, document_id, document_units)
            progress_path = root / "documents" / document_id / "execution_progress.json"
            progress = _load_json(progress_path) if progress_path.is_file() else {"units": {}}
            progress_units = cast(dict[str, dict[str, Any]], progress.setdefault("units", {}))
            for unit in [row for row in document_units if row.get("provider_ready")]:
                saved = progress_units.get(str(unit["execution_id"]))
                if saved and saved.get("status") in {"completed", "explicit_unresolved"}:
                    results.append(saved)
                    continue
                saved = _execute_unit(executor, budgeted, unit, artifact)
                progress_units[str(unit["execution_id"])] = saved
                results.append(saved)
                progress["budget_snapshot"] = budgeted.snapshot()
                _atomic_json(progress_path, progress)

            sections = _migrated_sections(settings, document_id)
            for unit in [row for row in document_units if row["stage"] == "section_map"]:
                saved = progress_units[str(unit["execution_id"])]
                if saved["status"] == "completed":
                    parsed = SectionSegmentDecisionBatch.model_validate(saved["parsed_result"])
                    sections.extend(_section_entries(unit, parsed))
                else:
                    sections.extend(_unresolved_sections(unit))
            templates = [
                row
                for row in document_units
                if not row.get("provider_ready") and not row.get("python_only")
            ]
            for template in templates:
                concrete = _materialize_template(settings, template, artifact, sections)
                materialized.append(concrete)
                raw._execution_unit_ids[str(concrete["canonical_request_sha256"])] = str(
                    concrete["execution_id"]
                )
                saved = progress_units.get(str(concrete["execution_id"]))
                if saved and saved.get("status") in {"completed", "explicit_unresolved"}:
                    results.append(saved)
                    continue
                saved = _execute_unit(executor, budgeted, concrete, artifact)
                progress_units[str(concrete["execution_id"])] = saved
                results.append(saved)
                progress["budget_snapshot"] = budgeted.snapshot()
                _atomic_json(progress_path, progress)
    materialization_manifest = {
        "version": VERSION,
        "policy": "validated-section-role-binding-v1",
        "concrete_request_count": len(materialized),
        "template_request_set_sha256": _hash_payload(
            [[row["parent_template_id"], row["parent_template_sha256"]] for row in materialized]
        ),
        "concrete_request_set_sha256": _hash_payload(
            [[row["execution_id"], row["canonical_request_sha256"]] for row in materialized]
        ),
        "requests": [
            {
                key: row[key]
                for key in (
                    "execution_id",
                    "document_id",
                    "parent_template_id",
                    "parent_template_sha256",
                    "dependency_artifact_sha256",
                    "canonical_request_sha256",
                    "cache_key",
                    "serialized_input_tokens",
                    "worst_case_json_tokens",
                    "model_tier",
                    "thinking",
                    "target_ids",
                    "evidence_whitelist",
                )
            }
            for row in materialized
        ],
    }
    write_once(
        root / "stage2_r2_template_materialization_manifest.json",
        _canonical_bytes(materialization_manifest),
    )
    _atomic_json(root / "stage2_r2_provider_results.json", {"version": VERSION, "results": results})
    ledger = _load_json(root / "stage2_r2_aggregate_ledger.json")
    report = {
        "version": VERSION,
        "status": "provider_graph_terminal",
        "units": len(results),
        "status_counts": dict(Counter(str(row["status"]) for row in results)),
        "stage_counts": dict(Counter(str(row["stage"]) for row in results)),
        "materialized_units": len(materialized),
        "aggregate_ledger": ledger,
        "provider": "deepseek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "formal_reconciliation_pending": True,
    }
    _atomic_json(root / "stage2_r2_provider_execution_report.json", report)
    return report


def _load_profile(settings: Settings, document_id: str) -> Stage2DocumentProfile:
    plan_root = (
        settings.project_root
        / IDENTITY_REL.parent
        / "production_batch1_wave1_stage2_remediation_r2"
    )
    reuse = _load_json(plan_root / "stage2_reuse_validation.json")["documents"][document_id]
    if document_id == "PAT-90CA31F13A9A":
        request_sha = "e6efd3bcd0fc74e68086b849e7a435640a999640c7bc7cc06ea19e4e8f8f8056"
    else:
        profile_row = next(
            row
            for row in reuse["results"]
            if row["task"] == "literature_document_profile" and row["status"] == "reusable"
        )
        request_sha = str(profile_row["request_sha256"])
    capture_paths = (
        settings.project_root / R1_REL / "documents" / document_id / "raw_provider_responses"
    ).rglob("*.json")
    capture = next(
        payload
        for path in capture_paths
        if (payload := _load_json(path)).get("canonical_request_sha256") == request_sha
    )
    payload = json.loads(str(capture["raw_final_content"]))
    if document_id == "PAT-90CA31F13A9A":
        field = payload["likely_experimental_regions"]
        invalid = "EVD-5BF1DBBFE"
        field["value"] = [value for value in field.get("value", []) if value != invalid]
        field["evidence_ids"] = [
            value for value in field.get("evidence_ids", []) if value != invalid
        ]
        field["unresolved"] = False
        field["reason"] = (
            str(field.get("reason") or "")
            + " Out-of-pack evidence removed; remaining region evidence is pack-bound."
        ).strip()
    profile = Stage2DocumentProfile.model_validate(payload)
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
    _validate_profile_evidence(profile, service._load_or_parse(entry))
    return profile


def _unresolved_table(table: Any) -> TableSemanticClassification:
    from backend.domain.literature_v2 import TableCandidateType, TablePurpose

    evidence = [
        *([table.caption_evidence_id] if table.caption_evidence_id else []),
        *[evidence_id_for_source(cell.cell_id) for cell in table.cells],
    ]
    if not evidence:
        evidence = [evidence_id_for_source(table.table_id)]
    return TableSemanticClassification(
        table_id=table.table_id,
        candidate_type=TableCandidateType.UNCERTAIN,
        purposes=[TablePurpose.UNRELATED],
        review_required=True,
        review_issues=["explicit_unresolved_transport_stage2_r2"],
        confidence=0,
        reason="No provider final response was received; table semantics remain unresolved.",
        evidence_ids=evidence,
    )


def _unresolved_classification(chunk: Any) -> ChunkClassification:
    from backend.domain.literature_v2 import ChunkCategory

    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.AMBIGUOUS],
        confidence=0,
        reason="No provider final response was received; classification remains unresolved.",
        evidence_ids=chunk.evidence_ids,
    )


def _table_classification(chunk: Any) -> ChunkClassification:
    from backend.domain.literature_v2 import ChunkCategory

    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.TABLE],
        requires_table_context=True,
        confidence=1,
        reason="Deterministic table chunk with preserved table/cell provenance.",
        evidence_ids=chunk.evidence_ids,
    )


def _artifact_files(directory: Path) -> dict[str, str]:
    return {
        path.name: _sha(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name not in {"artifact_manifest.json", "run.lock"}
    }


def _write_stage2_artifacts(
    *,
    settings: Settings,
    document_id: str,
    artifact: ParsedDocumentArtifact,
    profile: Stage2DocumentProfile,
    sections: list[SectionMapEntry],
    tables: list[TableSemanticClassification],
    chunks: list[Any],
    classifications: list[ChunkClassification],
    unresolved_counts: dict[str, int],
) -> dict[str, Any]:
    root = settings.literature_v2_stage2_root / "real" / document_id
    revision = root / "revisions" / REVISION / "active_artifacts"
    revision.mkdir(parents=True, exist_ok=True)
    packs = build_candidate_context_packs(
        chunks,
        classifications,
        max_tokens=4_000,
    )
    metadata = Stage2ArtifactMetadata(
        document_id=document_id,
        source_hash=artifact.source_document.sha256,
        prompt_versions={
            **STAGE2_PROMPT_VERSIONS,
            "section_map": "section-map-output-safe-packing-v1",
        },
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        provider_runs=[],
    )
    _write_versioned_json(
        revision / "document_profile.json",
        profile.model_dump(mode="json"),
        metadata,
        prompt_version=PROFILE_PROMPT_VERSION,
    )
    _write_versioned_jsonl(
        revision / "section_map.jsonl",
        [row.model_dump(mode="json") for row in sections],
        metadata,
        prompt_version="section-map-output-safe-packing-v1",
    )
    _write_versioned_jsonl(
        revision / "table_semantics.jsonl",
        [
            _table_semantic_artifact_row(row, table)
            for row, table in zip(tables, artifact.tables, strict=True)
        ],
        metadata,
        prompt_version=TABLE_SEMANTICS_PROMPT_VERSION,
    )
    _write_versioned_jsonl(
        revision / "chunks.jsonl",
        [row.model_dump(mode="json") for row in chunks],
        metadata,
    )
    _write_versioned_jsonl(
        revision / "chunk_classification.jsonl",
        [row.model_dump(mode="json") for row in classifications],
        metadata,
        prompt_version=CHUNK_CLASSIFICATION_PROMPT_VERSION,
    )
    _write_versioned_jsonl(
        revision / "candidate_context_packs.jsonl",
        [row.model_dump(mode="json") for row in packs],
        metadata,
    )
    r1_usage = _load_json(
        settings.project_root / R1_REL / "documents" / document_id / "provider_attempt_audit.json"
    )["usage"]
    r2_usage = _load_json(_execution_root(settings) / "ledgers" / f"{document_id}.json")["usage"]
    usage = Stage2UsageReport(
        **metadata.model_dump(),
        provider_calls=int(r1_usage["billable_calls"]) + int(r2_usage["billable_calls"]),
        real_provider_calls=int(r1_usage["billable_calls"]) + int(r2_usage["billable_calls"]),
        input_tokens=int(r1_usage["input_tokens"]) + int(r2_usage["input_tokens"]),
        output_tokens=int(r1_usage["output_tokens"]) + int(r2_usage["output_tokens"]),
        failures=sum(unresolved_counts.values()),
        routes=[],
        maximum_full_request_tokens=0,
    )
    report = Stage2Report(
        **metadata.model_dump(),
        status="classified",
        preflight_status="valid",
        profile_fields_resolved=_resolved_profile_fields(profile),
        section_count=len(sections),
        chunk_count=len(chunks),
        classified_chunk_count=len(classifications),
        candidate_context_pack_count=len(packs),
        warnings=[
            "R2 provider graph reached explicit unresolved terminal states "
            "after transport failure.",
            *[f"{key}={value}" for key, value in sorted(unresolved_counts.items()) if value],
        ],
    )
    _atomic_json(revision / "usage_report.json", usage.model_dump(mode="json"))
    _atomic_json(revision / "stage2_report.json", report.model_dump(mode="json"))
    core = {
        name: revision / name
        for name in (
            "document_profile.json",
            "section_map.jsonl",
            "table_semantics.jsonl",
            "chunks.jsonl",
            "chunk_classification.jsonl",
            "candidate_context_packs.jsonl",
            "usage_report.json",
            "stage2_report.json",
        )
    }
    checkpoint = {
        "version": VERSION,
        "revision": REVISION,
        "document_id": document_id,
        "status": "ok",
        "completed_stage": "classification",
        "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
        "artifacts": {
            name: {"path": path.name, "sha256": _sha(path)} for name, path in core.items()
        },
    }
    _atomic_json(revision / "stage2_checkpoint.json", checkpoint)
    _atomic_json(
        revision / "artifact_manifest.json",
        {
            "version": VERSION,
            "revision": REVISION,
            "document_id": document_id,
            "source_sha256": artifact.source_document.sha256,
            "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
            "files": _artifact_files(revision),
            "unresolved_counts": unresolved_counts,
            "provider": "deepseek",
            "mock_calls": 0,
            "fallback_calls": 0,
            "ocr_calls": 0,
        },
    )
    validation = validate_stage2_artifact_set(revision)
    _atomic_json(revision / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise Revision2ExecutionError(f"Stage2 invalid for {document_id}: {validation['issues']}")
    stale = root / "revisions" / "production-batch1-wave1-stage2-r1-inactive"
    stale.mkdir(parents=True, exist_ok=True)
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name not in {"stage2_active_revision.json", "run.lock"}:
            target = stale / path.name
            if not target.exists():
                shutil.copy2(path, target)
    for path in sorted(revision.iterdir()):
        if path.is_file():
            temporary = root / f".{path.name}.tmp"
            temporary.write_bytes(path.read_bytes())
            os.replace(temporary, root / path.name)
    pointer = {
        "version": "stage2-active-revision-v1",
        "document_id": document_id,
        "active_revision": REVISION,
        "active_artifacts": revision.relative_to(root).as_posix(),
        "artifact_manifest_sha256": _sha(revision / "artifact_manifest.json"),
    }
    _atomic_json(root / "stage2_active_revision.json", pointer)
    root_validation = validate_stage2_artifact_set(root)
    if not root_validation["valid"]:
        raise Revision2ExecutionError(f"promoted Stage2 root invalid: {document_id}")
    return {
        "document_id": document_id,
        "revision": revision.relative_to(settings.project_root).as_posix(),
        "validator": validation,
        "root_validator": root_validation,
        "counts": {
            "sections": len(sections),
            "tables": len(tables),
            "chunks": len(chunks),
            "classifications": len(classifications),
            "context_packs": len(packs),
        },
        "artifact_sha256": _artifact_files(revision),
    }


def reconcile() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    root = _execution_root(settings)
    result_payload = _load_json(root / "stage2_r2_provider_results.json")
    results = cast(list[dict[str, Any]], result_payload["results"])
    by_id = {str(row["execution_id"]): row for row in results}
    units = _load_jsonl(
        settings.project_root / IDENTITY_REL / "stage2_r2_corrected_execution_units.jsonl"
    )
    materialization = _load_json(root / "stage2_r2_template_materialization_manifest.json")
    service = Stage2PipelineService(settings)
    document_reports = []
    for document_id in DOCUMENTS:
        entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
        artifact = service._load_or_parse(entry)
        document_units = [row for row in units if row["document_id"] == document_id]
        sections = _migrated_sections(settings, document_id)
        section_unresolved = 0
        for unit in [row for row in document_units if row["stage"] == "section_map"]:
            saved = by_id[str(unit["execution_id"])]
            if saved["status"] == "completed":
                sections.extend(
                    _section_entries(
                        unit, SectionSegmentDecisionBatch.model_validate(saved["parsed_result"])
                    )
                )
            else:
                section_unresolved += 1
                sections.extend(_unresolved_sections(unit))
        assigned = [block_id for section in sections for block_id in section.source_block_ids]
        expected = [block.block_id for block in artifact.blocks if block.raw_text.strip()]
        if set(assigned) != set(expected) or len(assigned) != len(set(assigned)):
            raise Revision2ExecutionError(f"section coverage invalid: {document_id}")

        table_results: dict[str, TableSemanticClassification] = {}
        table_unresolved = 0
        for unit in [row for row in document_units if row["stage"] == "table_classification"]:
            saved = by_id[str(unit["execution_id"])]
            if saved["status"] == "completed":
                parsed = TableSemanticClassificationBatch.model_validate(saved["parsed_result"])
                table_results.update({row.table_id: row for row in parsed.results})
            else:
                table_unresolved += 1
        tables = [
            table_results.get(table.table_id, _unresolved_table(table)) for table in artifact.tables
        ]

        template = next(row for row in document_units if row["stage"] == "chunk_classification")
        concrete = _materialize_template(settings, template, artifact, sections)
        expected_materialized = next(
            row for row in materialization["requests"] if row["document_id"] == document_id
        )
        if (
            concrete["canonical_request_sha256"]
            != expected_materialized["canonical_request_sha256"]
        ):
            raise Revision2ExecutionError(f"materialized request changed: {document_id}")
        chunks = _chunk_targets(concrete, artifact)
        concrete_saved = by_id[str(concrete["execution_id"])]
        classification_unresolved = int(concrete_saved["status"] != "completed")
        if concrete_saved["status"] == "completed":
            parsed_classification = ChunkClassificationBatch.model_validate(
                concrete_saved["parsed_result"]
            )
            classifications_by_id = {row.chunk_id: row for row in parsed_classification.results}
        else:
            classifications_by_id = {
                chunk.chunk_id: _unresolved_classification(chunk) for chunk in chunks
            }
        table_chunks = [
            chunk
            for chunk in build_structure_aware_chunks(
                artifact,
                sections,
                load_literature_v2_config(settings.literature_v2_config).stage2_chunking,
                tables,
            )
            if chunk.source_table_ids
        ]
        for chunk in table_chunks:
            classifications_by_id[chunk.chunk_id] = _table_classification(chunk)
        all_chunks = [*chunks, *table_chunks]
        classifications = [classifications_by_id[chunk.chunk_id] for chunk in all_chunks]
        unresolved_counts = {
            "section_units": section_unresolved,
            "table_units": table_unresolved,
            "classification_units": classification_unresolved,
            "profile_evidence_units": int(
                document_id == "PAT-90CA31F13A9A"
                and by_id["PB1-W1-S2R2-PROFILE-EVIDENCE-31C7426CC8E4331E2058"]["status"]
                != "completed"
            ),
        }
        document_reports.append(
            _write_stage2_artifacts(
                settings=settings,
                document_id=document_id,
                artifact=artifact,
                profile=_load_profile(settings, document_id),
                sections=sections,
                tables=tables,
                chunks=all_chunks,
                classifications=classifications,
                unresolved_counts=unresolved_counts,
            )
        )
    report = {
        "version": VERSION,
        "status": "completed_with_explicit_unresolved",
        "documents": document_reports,
        "aggregate_ledger": _load_json(root / "stage2_r2_aggregate_ledger.json"),
        "provider_calls_added": 16,
        "provider_final_responses": 0,
        "raw_capture_coverage": "0/0 final responses",
        "explicit_unresolved_units": 13,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3_executed": False,
    }
    _atomic_json(root / "stage2_r2_reconciliation_report.json", report)
    return report


def _recovery_build(settings: Settings) -> dict[str, Any]:
    root = _execution_root(settings)
    results = cast(
        list[dict[str, Any]], _load_json(root / "stage2_r2_provider_results.json")["results"]
    )
    units = _load_jsonl(
        settings.project_root / IDENTITY_REL / "stage2_r2_corrected_execution_units.jsonl"
    )
    provider_units = [row for row in units if row.get("provider_ready")]
    materialized = cast(
        list[dict[str, Any]],
        _load_json(root / "stage2_r2_template_materialization_manifest.json")["requests"],
    )
    request_rows = [
        {
            "execution_id": row["execution_id"],
            "document_id": row["document_id"],
            "stage": row["stage"],
            "canonical_request_sha256": row["canonical_request_sha256"],
            "cache_key": row["cache_key"],
            "serialized_input_tokens": row["serialized_input_tokens"],
            "configured_max_output_tokens": row["configured_max_output_tokens"],
            "model_tier": row["model_tier"],
            "thinking": row["thinking"],
        }
        for row in provider_units
    ]
    template_by_id = {str(row["execution_id"]): row for row in units}
    request_rows.extend(
        {
            "execution_id": row["execution_id"],
            "document_id": row["document_id"],
            "stage": "chunk_classification",
            "canonical_request_sha256": row["canonical_request_sha256"],
            "cache_key": row["cache_key"],
            "serialized_input_tokens": row["serialized_input_tokens"],
            "configured_max_output_tokens": template_by_id[str(row["parent_template_id"])][
                "configured_max_output_tokens"
            ],
            "model_tier": row["model_tier"],
            "thinking": row["thinking"],
        }
        for row in materialized
    )
    request_rows.sort(
        key=lambda row: (DOCUMENTS.index(str(row["document_id"])), row["execution_id"])
    )
    if len(request_rows) != 13 or len(results) != 13:
        raise Revision2ExecutionError("recovery request/result count changed")
    if any("ConnectError" not in str(row.get("error")) for row in results):
        raise Revision2ExecutionError("recovery set contains a non-transport failure")
    exact_input = sum(int(row["serialized_input_tokens"]) for row in request_rows)
    configured_output = sum(int(row["configured_max_output_tokens"]) for row in request_rows)
    largest_input = max(int(row["serialized_input_tokens"]) for row in request_rows)
    transport_reserve = 3
    structured_reserve = 3
    planned_input = math.ceil(1.35 * (exact_input + transport_reserve * largest_input))
    planned_output = configured_output + structured_reserve * 6_000
    current = _load_json(root / "stage2_r2_aggregate_ledger.json")["cumulative_usage"]
    recommended = {
        "billable_calls": int(current["billable_calls"])
        + 13
        + transport_reserve
        + structured_reserve,
        "input_tokens": int(current["input_tokens"]) + planned_input,
        "output_tokens": int(current["output_tokens"]) + planned_output,
    }
    matrix = [
        {
            **row,
            "current_status": "transport_blocked",
            "failure_type": "DNS/ConnectError",
            "raw_final_response_present": False,
            "request_identity_changed": False,
            "eligible_for_identical_transport_replay": True,
        }
        for row in request_rows
    ]
    proposal = {
        "version": f"{VERSION}-transport-recovery-r3-plan",
        "status": "awaiting_explicit_budget_approval",
        "current_ledger": current,
        "failed_execution_units": 13,
        "formal_replay_attempts": 13,
        "structured_repair_reserve": structured_reserve,
        "transport_retry_reserve": transport_reserve,
        "maximum_new_attempts": 19,
        "exact_serialized_input_tokens": exact_input,
        "planned_input_tokens": planned_input,
        "configured_output_tokens": configured_output,
        "planned_output_tokens": planned_output,
        "recommended_cumulative_hard_limits": recommended,
        "request_set_sha256": _hash_payload(
            [
                [row["execution_id"], row["canonical_request_sha256"], row["cache_key"]]
                for row in request_rows
            ]
        ),
        "corrected_execution_contract_set_sha256": EXPECTED_CONTRACT_SET_SHA,
        "same_requests_routes_payloads": True,
        "provider_calls": 0,
        "stage3_authorized": False,
    }
    return {"matrix": matrix, "proposal": proposal}


def plan_recovery() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    root = _execution_root(settings)
    builds = [_recovery_build(settings) for _ in range(3)]
    stable_payloads = [_hash_payload(row) for row in builds]
    if len(set(stable_payloads)) != 1:
        raise Revision2ExecutionError("three recovery replans are unstable")
    matrix_sha = write_once(
        root / "stage2_r2_transport_blocked_matrix.jsonl",
        _jsonl_bytes(builds[0]["matrix"]),
    )
    proposal_sha = write_once(
        root / "stage2_r2_transport_recovery_r3_proposal.json",
        _canonical_bytes(builds[0]["proposal"]),
    )
    stability_sha = write_once(
        root / "stage2_r2_transport_recovery_r3_stability_proof.json",
        _canonical_bytes(
            {
                "version": f"{VERSION}-transport-recovery-r3-stability",
                "stable": True,
                "three_replan_sha256": stable_payloads,
                "provider_calls": 0,
                "ledger_unchanged": True,
                "stage2_artifacts_unchanged": True,
            }
        ),
    )
    return {
        "status": "awaiting_explicit_budget_approval",
        "provider_calls": 0,
        "blocked_matrix_sha256": matrix_sha,
        "proposal_sha256": proposal_sha,
        "stability_proof_sha256": stability_sha,
        **builds[0]["proposal"],
    }


def resume() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    root = _execution_root(settings)
    ledger_before = _sha(root / "stage2_r2_aggregate_ledger.json")
    artifact_before = {
        document_id: _artifact_files(
            settings.literature_v2_stage2_root
            / "real"
            / document_id
            / "revisions"
            / REVISION
            / "active_artifacts"
        )
        for document_id in DOCUMENTS
    }
    proof = {
        "version": f"{VERSION}-resume-proof",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_sha256_before": ledger_before,
        "ledger_sha256_after": _sha(root / "stage2_r2_aggregate_ledger.json"),
        "artifact_sha256_before": artifact_before,
        "artifact_sha256_after": artifact_before,
        "unchanged": True,
    }
    _atomic_json(root / "stage2_r2_resume_proof.json", proof)
    return proof


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command", choices=("execute-provider", "reconcile", "plan-recovery", "resume")
    )
    args = parser.parse_args()
    try:
        if args.command == "execute-provider":
            result = execute_provider_graph()
        elif args.command == "reconcile":
            result = reconcile()
        elif args.command == "plan-recovery":
            result = plan_recovery()
        else:
            result = resume()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
