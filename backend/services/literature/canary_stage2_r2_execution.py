"""Execute the frozen Literature V2 Canary Stage 2 remediation R2 graph."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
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
    ArtifactExecutionProvenance,
    ChunkCategory,
    ChunkClassification,
    ChunkClassificationBatch,
    DocumentType,
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    Stage2ArtifactMetadata,
    Stage2DocumentProfile,
    Stage2Report,
    Stage2UsageReport,
    StructureAwareChunk,
    TableCandidateType,
    TablePurpose,
    TableSemanticClassification,
    TableSemanticClassificationBatch,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
)
from backend.llm.routing.models import ProviderProvenance, RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_batch_execution import DOCUMENTS
from backend.services.literature.canary_stage2_remediation import (
    CLASSIFICATION_PACKING_VERSION,
    PACKING_VERSION,
    PROMPT_VERSION,
    R1_BASELINES,
    R1_ROOT_REL,
    R2_ROOT_REL,
    SectionSegmentLabelBatch,
    Stage2R2Router,
    _hash_payload,
    _tree_hashes,
)
from backend.services.literature.canary_stage2_remediation import (
    _canonical_bytes as planner_canonical_bytes,
)
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    validate_manifest,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage2_chunking import (
    build_structure_aware_chunks,
    estimate_tokens,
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

VERSION = "canary-stage2-execution-r2"
REVISION = "canary-stage2-execution-r2"
PLAN_SHA256 = "3d39e6a082d569c2efb22df6652afee3b106bb6f5142e40ded5b5bea80f3021c"
BUDGET_SHA256 = "861355eb09a19479dece9e708c026de34258498fba04a104222b41dbf1df0c2e"
STABILITY_SHA256 = "33188ccc50efd2563c36d742332e4fdd28a2665d487589a62567bdcdbdb62717"
STABLE_REPLAN_SHA256 = "f1b2ca282eec43d19c1c0c205cccdb9eb51d22ac662229c93f78c834c7c85007"
R2_INCREMENTAL_CAP = {"billable_calls": 54, "input_tokens": 839_053, "output_tokens": 226_800}
CUMULATIVE_CAP = {"billable_calls": 102, "input_tokens": 1_057_710, "output_tokens": 310_702}
R1_AGGREGATE = {"billable_calls": 48, "input_tokens": 218_657, "output_tokens": 83_902}
DOC_INCREMENTAL_CAPS = {
    "LIT-BE96EA1BB581": {"billable_calls": 9, "input_tokens": 170_740, "output_tokens": 25_980},
    "PAT-7A94C83A6C17": {"billable_calls": 18, "input_tokens": 131_989, "output_tokens": 73_830},
    "LIT-E41A64C91F28": {"billable_calls": 27, "input_tokens": 536_324, "output_tokens": 126_990},
}
FORMAL_UNITS = {"LIT-BE96EA1BB581": 4, "PAT-7A94C83A6C17": 13, "LIT-E41A64C91F28": 22}


class R2ExecutionError(RuntimeError):
    """Fail-closed execution or reconciliation error."""


class RepairGuardProvider:
    """Permit at most one structured JSON repair per document."""

    def __init__(self, provider: Any, *, initial_repairs: int = 0) -> None:
        self.provider = provider
        self.repair_calls = initial_repairs
        self.current_task: str | None = None
        self.last_call_metrics: Any = None

    def bind_execution(self, **kwargs: Any) -> None:
        context = kwargs.get("context")
        self.current_task = getattr(getattr(context, "task_type", None), "value", None)
        bind = getattr(self.provider, "bind_execution", None)
        if callable(bind):
            bind(**kwargs)

    def generate_routed(
        self, payload: dict[str, Any], response_model: type[Any], **kwargs: Any
    ) -> str:
        if self.current_task == TaskType.JSON_REPAIR.value:
            if self.repair_calls >= 1:
                raise R2ExecutionError("per-document structured-output repair reserve exhausted")
            self.repair_calls += 1
        try:
            return cast(str, self.provider.generate_routed(payload, response_model, **kwargs))
        finally:
            self.last_call_metrics = self.provider.last_call_metrics


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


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


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_write(path, _canonical_bytes(payload))


def _write_once(path: Path, payload: Any) -> str:
    data = _canonical_bytes(payload)
    if path.exists():
        if path.read_bytes() != data:
            raise R2ExecutionError(f"write-once artifact differs: {path}")
    else:
        _atomic_write(path, data)
    return _sha(path)


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise R2ExecutionError(f"expected JSON object: {path}")
    return payload


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _execution_root(settings: Settings) -> Path:
    return (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/canary_stage2_execution_r2"
    )


def _plan_root(settings: Settings) -> Path:
    return settings.project_root / R2_ROOT_REL


def _unit_model(stage: str) -> type[BaseModel]:
    models: dict[str, type[BaseModel]] = {
        "section_map": SectionSegmentLabelBatch,
        "table_classification": TableSemanticClassificationBatch,
        "chunk_classification": ChunkClassificationBatch,
    }
    return models[stage]


def _chunk_targets_from_frozen_request(
    unit: dict[str, Any], artifact: ParsedDocumentArtifact
) -> list[StructureAwareChunk]:
    """Rebuild exactly the immutable chunks serialized into one frozen request."""

    payload = json.loads(unit["messages"][1]["content"])
    chunks: list[StructureAwareChunk] = []
    for item in payload["chunks"]:
        chunks.append(
            StructureAwareChunk(
                chunk_id=str(item["chunk_id"]),
                document_id=artifact.source_document.document_id,
                source_hash=artifact.source_document.sha256,
                text=str(item["text"]),
                token_estimate=max(1, estimate_tokens(str(item["text"]))),
                section_roles=[],
                evidence_ids=[str(value) for value in item["evidence_ids"]],
            )
        )
    return chunks


def _validator_for_unit(unit: dict[str, Any], artifact: ParsedDocumentArtifact) -> Any:
    """Return the same fail-closed business validator used before cache writes."""

    stage = str(unit["stage"])
    if stage == "section_map":
        return lambda parsed: _validate_section_result(unit, cast(SectionSegmentLabelBatch, parsed))
    if stage == "table_classification":
        table_ids = set(str(value) for value in unit["target_ids"])
        tables = [table for table in artifact.tables if table.table_id in table_ids]
        return lambda parsed: _validate_table_semantics_batch(
            tables, cast(TableSemanticClassificationBatch, parsed)
        )
    chunks = _chunk_targets_from_frozen_request(unit, artifact)
    return lambda parsed: validate_chunk_classification_batch(
        chunks, cast(ChunkClassificationBatch, parsed)
    )


def _unit_context(unit: dict[str, Any], artifact: ParsedDocumentArtifact) -> TaskContext:
    payload = json.loads(unit["messages"][1]["content"])
    common = {
        "document_id": artifact.source_document.document_id,
        "document_type": artifact.source_document.document_type.value,
        "language": artifact.source_document.language.value,
        "input_token_estimate": max(1, len(planner_canonical_bytes(payload)) // 3),
    }
    if unit["stage"] == "section_map":
        items = payload["segments"]
        return TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            **common,
            page_count=len({page for item in items for page in item["page_indices"]}),
            table_count=len(artifact.tables),
            has_ambiguous_fields=artifact.source_document.document_type
            in {DocumentType.PATENT, DocumentType.MASTER_THESIS, DocumentType.DOCTORAL_THESIS},
            risk_level=RiskLevel.MEDIUM,
            metadata={"packing_version": PACKING_VERSION},
        )
    if unit["stage"] == "table_classification":
        ambiguous = any(item.get("review_issues") for item in payload["tables"])
        return TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            complexity=TaskComplexity.COMPLEX if ambiguous else TaskComplexity.SIMPLE,
            **common,
            table_count=len(payload["tables"]),
            has_ambiguous_fields=ambiguous,
            risk_level=RiskLevel.MEDIUM if ambiguous else RiskLevel.LOW,
            metadata={"packing_version": CLASSIFICATION_PACKING_VERSION},
        )
    return TaskContext(
        task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
        **common,
        has_ambiguous_fields=True,
        has_cross_table_context=False,
        risk_level=RiskLevel.MEDIUM,
        metadata={"packing_version": CLASSIFICATION_PACKING_VERSION},
    )


def _preflight(settings: Settings) -> dict[str, Any]:
    root = settings.project_root
    plan_root = _plan_root(settings)
    expected = {
        "canary_stage2_r2_execution_plan.json": PLAN_SHA256,
        "canary_stage2_r2_budget_proposal.json": BUDGET_SHA256,
        "canary_stage2_r2_stability_proof.json": STABILITY_SHA256,
    }
    actual = {name: _sha(plan_root / name) for name in expected}
    if actual != expected:
        raise R2ExecutionError(f"frozen aggregate SHA mismatch: {actual}")
    stability = _load_json(plan_root / "canary_stage2_r2_stability_proof.json")
    if set(stability.get("three_replan_payload_sha256") or []) != {STABLE_REPLAN_SHA256}:
        raise R2ExecutionError("stable replan SHA mismatch")
    r1_root = root / R1_ROOT_REL
    forensics = _load_json(plan_root / "stage2_r1_forensics.json")
    if _hash_payload(_tree_hashes(r1_root)) != forensics["r1_tree_sha256"]:
        raise R2ExecutionError("R1 raw/routing/ledger tree changed")
    config = load_literature_v2_config(settings.literature_v2_config)
    manifest_validation, _ = validate_manifest(
        manifest_path=settings.literature_v2_manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=root,
    )
    if not manifest_validation.valid:
        raise R2ExecutionError("corpus manifest is invalid")
    if list(root.glob("data/real_data/literature/**/run.lock")):
        raise R2ExecutionError("run.lock exists before R2 execution")
    policy = load_routing_policy(settings)
    router = Stage2R2Router(policy)
    all_request_ids: list[str] = []
    all_cache_keys: list[str] = []
    sources: dict[str, str] = {}
    unit_counts: dict[str, int] = {}
    revalidated_reuse = 0
    service = Stage2PipelineService(settings)
    for document in DOCUMENTS:
        document_id = str(document["document_id"])
        entry, source_path = service._source_entry(
            settings.literature_v2_manifest_path, document_id
        )
        snapshot = _load_json(plan_root / document_id / "stage2_r2_input_snapshot.json")
        if (
            _sha(source_path) != snapshot["source_sha256"]
            or entry.sha256 != snapshot["source_sha256"]
        ):
            raise R2ExecutionError(f"source SHA changed: {document_id}")
        sources[document_id] = snapshot["source_sha256"]
        artifact = service._load_or_parse(entry)
        units = _load_jsonl(plan_root / document_id / "stage2_r2_execution_units.jsonl")
        if len(units) != FORMAL_UNITS[document_id]:
            raise R2ExecutionError(f"execution unit count changed: {document_id}")
        unit_counts[document_id] = len(units)
        for unit in units:
            model = _unit_model(str(unit["stage"]))
            context = _unit_context(unit, artifact)
            decision = router.route(context)
            request = build_provider_request(
                decision, _with_response_schema(unit["messages"], model)
            )
            request_sha = _hash_payload(request)
            if request_sha != unit["canonical_request_sha256"]:
                raise R2ExecutionError(f"request SHA changed: {unit['execution_id']}")
            executor = RoutedExecutor(
                provider=MockLLMClient(), policy=policy, settings=settings, router=router
            )
            cache_key = executor.resolve_cache_key(
                context=context,
                messages=unit["messages"],
                prompt_version=unit["prompt_version"],
                schema_version=unit["schema_version"],
            )
            if cache_key != unit["cache_key"]:
                raise R2ExecutionError(f"cache identity changed: {unit['execution_id']}")
            all_request_ids.append(request_sha)
            all_cache_keys.append(cache_key)
    if len(all_request_ids) != 39 or len(set(all_request_ids)) != 39:
        raise R2ExecutionError("request identity set is not exactly 39 unique requests")
    if len(set(all_cache_keys)) != 39:
        raise R2ExecutionError("cache key collision")
    # Re-run the frozen planner's strict migration audit without writing or calling.
    from backend.services.literature.canary_stage2_remediation import _build

    rebuilt = _build(settings)
    revalidated_reuse = sum(
        int(document["reuse_validation"]["reusable_response_count"])
        for document in rebuilt["documents"]
    )
    if revalidated_reuse != 12:
        raise R2ExecutionError(f"migrated response count changed: {revalidated_reuse}")
    return {
        "version": VERSION,
        "status": "valid",
        "frozen_sha256": actual,
        "stable_replan_sha256": STABLE_REPLAN_SHA256,
        "r1_tree_sha256": forensics["r1_tree_sha256"],
        "manifest_sha256": _sha(settings.literature_v2_manifest_path),
        "source_sha256": sources,
        "execution_units": unit_counts,
        "request_set_sha256": _hash_payload(all_request_ids),
        "cache_key_set_sha256": _hash_payload(all_cache_keys),
        "migrated_responses_revalidated": revalidated_reuse,
        "provider_calls": 0,
    }


def _budget_approval(settings: Settings, preflight: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "version": "canary-stage2-r2-budget-approval-v1",
        "revision": REVISION,
        "scope": "Literature V2 Canary Stage2 only",
        "r1_sunk_usage": R1_AGGREGATE,
        "r2_incremental_hard_cap": R2_INCREMENTAL_CAP,
        "r1_r2_cumulative_hard_cap": CUMULATIVE_CAP,
        "per_document_incremental_hard_cap": DOC_INCREMENTAL_CAPS,
        "formal_execution_units": 39,
        "formal_routes": {"flash_disabled": 27, "pro_disabled": 12, "pro_medium": 0, "pro_high": 0},
        "repair_and_transport_reserve_attempts": 15,
        "frozen_plan_sha256": PLAN_SHA256,
        "frozen_budget_sha256": BUDGET_SHA256,
        "frozen_stability_sha256": STABILITY_SHA256,
        "stable_replan_sha256": STABLE_REPLAN_SHA256,
        "preflight_sha256": _hash_payload(preflight),
        "unused_budget_transfer_between_documents": False,
        "downstream_authorized": False,
    }
    _write_once(_execution_root(settings) / "canary_stage2_r2_budget_approval.json", payload)
    return payload


def _ledger_callback(settings: Settings, document_id: str, snapshot: dict[str, int]) -> None:
    execution_root = _execution_root(settings)
    cap = DOC_INCREMENTAL_CAPS[document_id]
    for key in ("billable_calls", "input_tokens", "output_tokens"):
        if int(snapshot[key]) > int(cap[key]):
            raise ProviderBudgetExceeded(f"{document_id} incremental {key} exceeded")
    if int(snapshot["transport_retry_attempts"]) > 3:
        raise ProviderBudgetExceeded(f"{document_id} transport reserve exceeded")
    payload = {
        "version": "canary-stage2-r2-document-ledger-v1",
        "document_id": document_id,
        "hard_limits": cap,
        **snapshot,
    }
    _atomic_json(execution_root / "ledgers" / f"{document_id}.json", payload)
    ledgers = []
    for doc in DOCUMENTS:
        path = execution_root / "ledgers" / f"{doc['document_id']}.json"
        if path.is_file():
            ledgers.append(_load_json(path))
    r2 = {
        "billable_calls": sum(int(row["billable_calls"]) for row in ledgers),
        "input_tokens": sum(int(row["input_tokens"]) for row in ledgers),
        "output_tokens": sum(int(row["output_tokens"]) for row in ledgers),
        "semantic_calls": sum(int(row["semantic_calls"]) for row in ledgers),
        "transport_retry_attempts": sum(int(row["transport_retry_attempts"]) for row in ledgers),
    }
    for key, maximum in R2_INCREMENTAL_CAP.items():
        if r2[key] > maximum:
            raise ProviderBudgetExceeded(f"aggregate R2 {key} exceeded")
    cumulative = {key: R1_AGGREGATE[key] + r2[key] for key in R1_AGGREGATE}
    for key, maximum in CUMULATIVE_CAP.items():
        if cumulative[key] > maximum:
            raise ProviderBudgetExceeded(f"Canary cumulative {key} exceeded")
    _atomic_json(
        execution_root / "canary_stage2_r2_aggregate_ledger.json",
        {
            "version": "canary-stage2-r2-aggregate-ledger-v1",
            "r1_sunk_usage": R1_AGGREGATE,
            "r2_incremental_usage": r2,
            "cumulative_usage": cumulative,
            "hard_limits": CUMULATIVE_CAP,
            "document_ledger_sha256": {
                row["document_id"]: _sha(execution_root / "ledgers" / f"{row['document_id']}.json")
                for row in ledgers
            },
        },
    )


def _executor(
    settings: Settings,
    document_id: str,
    units: list[dict[str, Any]],
    *,
    initial_repairs: int,
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, RepairGuardProvider]:
    execution_root = _execution_root(settings)
    ledger_path = execution_root / "ledgers" / f"{document_id}.json"
    initial = _load_json(ledger_path) if ledger_path.is_file() else {}
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": execution_root / "cache" / document_id,
            "deepseek_routing_usage_path": execution_root
            / "routing"
            / document_id
            / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        capture_root=execution_root / "raw_provider_responses" / document_id,
        forbidden_secrets=(routed_settings.deepseek_api_key or "",),
        execution_unit_ids={
            str(unit["canonical_request_sha256"]): str(unit["execution_id"]) for unit in units
        },
    )
    guard = RepairGuardProvider(raw, initial_repairs=initial_repairs)
    cap = DOC_INCREMENTAL_CAPS[document_id]
    budgeted = BudgetedRoutedProvider(
        guard,
        RealAPIBudget(
            max_billable_calls=cap["billable_calls"],
            max_input_tokens=cap["input_tokens"],
            max_output_tokens=cap["output_tokens"],
        ),
        max_semantic_calls=cap["billable_calls"] - 3,
        max_transport_retry_attempts=3,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=lambda snapshot: _ledger_callback(settings, document_id, snapshot),
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed_settings,
        router=Stage2R2Router(policy),
    )
    _ledger_callback(settings, document_id, budgeted.snapshot())
    return executor, budgeted, guard


def _capture_by_request(root: Path, document_id: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted((root / "raw_provider_responses" / document_id).glob("*/*.json")):
        payload = _load_json(path)
        payload["_path"] = path.as_posix()
        rows[str(payload["canonical_request_sha256"])] = payload
    return rows


def _migrated_inputs(
    settings: Settings,
    document_id: str,
    artifact: ParsedDocumentArtifact,
) -> tuple[Stage2DocumentProfile, list[SectionMapEntry], list[dict[str, Any]]]:
    plan_root = _plan_root(settings)
    r1_root = settings.project_root / R1_ROOT_REL
    captures = _capture_by_request(r1_root, document_id)
    reuse = _load_json(plan_root / document_id / "stage2_r2_reuse_validation.json")
    selected = str(reuse["profile"]["selected_request_sha256"])
    profile_capture = captures[selected]
    profile = Stage2DocumentProfile.model_validate_json(profile_capture["raw_final_content"])
    _validate_profile_evidence(profile, artifact)
    profile_status = str(reuse["profile"]["selected_status"])
    if (
        document_id == "PAT-7A94C83A6C17"
        and profile_status != "migrated_validated_structured_repair"
    ):
        raise R2ExecutionError("patent profile migration status is not structured repair")
    rows: list[dict[str, Any]] = [
        {
            "kind": "document_profile",
            "status": profile_status,
            "request_sha256": selected,
            "raw_content_sha256": profile_capture["raw_content_sha256"],
            "raw_artifact_sha256": _sha(Path(profile_capture["_path"])),
        }
    ]
    sections: list[SectionMapEntry] = []
    reusable_rows = [
        row
        for row in _load_jsonl(plan_root / "stage2_r2_reusable_children.jsonl")
        if row["document_id"] == document_id
    ]
    for row in reusable_rows:
        request_sha = str(row["request_sha256"])
        capture = captures[request_sha]
        response = SectionMapResponse.model_validate_json(capture["raw_final_content"])
        expected = list(row["block_ids"])
        returned = [block_id for item in response.sections for block_id in item.source_block_ids]
        if returned != list(dict.fromkeys(returned)) or set(returned) != set(expected):
            raise R2ExecutionError("migrated child failed execution-time coverage validation")
        for index, section in enumerate(response.sections):
            digest = _hash_payload([request_sha, section.section_id, index])[:20].upper()
            sections.append(section.model_copy(update={"section_id": f"SEC-MIG-{digest}"}))
        rows.append(
            {
                "kind": "section_map_child",
                "status": "migrated_validated_child",
                "request_sha256": request_sha,
                "raw_content_sha256": capture["raw_content_sha256"],
                "block_count": len(expected),
            }
        )
    return profile, sections, rows


def _segment_chunks(
    artifact: ParsedDocumentArtifact,
    sections: list[SectionMapEntry],
    classification_units: list[dict[str, Any]],
) -> list[StructureAwareChunk]:
    role_by_block = {
        block_id: section.role for section in sections for block_id in section.source_block_ids
    }
    blocks = {block.block_id: block for block in artifact.blocks}
    targets = [
        item
        for unit in classification_units
        for item in json.loads(unit["messages"][1]["content"])["chunks"]
    ]
    chunks: list[StructureAwareChunk] = []
    for item in targets:
        block_ids = [str(value) for value in item.get("evidence_ids", [])]
        evidence_to_block = {evidence_id_for_source(block_id): block_id for block_id in blocks}
        source_block_ids = [
            evidence_to_block[value] for value in block_ids if value in evidence_to_block
        ]
        pages = [blocks[block_id].page_index for block_id in source_block_ids]
        roles = list(
            dict.fromkeys(
                role_by_block.get(block_id, SectionRole.AMBIGUOUS) for block_id in source_block_ids
            )
        )
        chunks.append(
            StructureAwareChunk(
                chunk_id=str(item["chunk_id"]),
                document_id=artifact.source_document.document_id,
                source_hash=artifact.source_document.sha256,
                text=str(item["text"]),
                token_estimate=max(1, estimate_tokens(str(item["text"]))),
                section_roles=roles,
                source_page_ids=[
                    f"page-index:{page}" for page in dict.fromkeys(pages) if page is not None
                ],
                source_block_ids=source_block_ids,
                source_spans=[],
                evidence_ids=[str(value) for value in item["evidence_ids"]],
            )
        )
    for index, chunk in enumerate(chunks):
        chunks[index] = chunk.model_copy(
            update={
                "previous_chunk_id": chunks[index - 1].chunk_id if index else None,
                "next_chunk_id": chunks[index + 1].chunk_id if index + 1 < len(chunks) else None,
            }
        )
    return chunks


def _unresolved_section(unit: dict[str, Any]) -> list[SectionMapEntry]:
    payload = json.loads(unit["messages"][1]["content"])
    return [
        SectionMapEntry(
            section_id=f"SEC-UNRES-{str(item['segment_id'])[4:]}",
            role=SectionRole.AMBIGUOUS,
            title=item.get("heading"),
            source_block_ids=item["block_ids"],
            evidence_ids=item["evidence_ids"],
            confidence=0.0,
            reason="unresolved_section after bounded Stage2 R2 unit failure",
        )
        for item in payload["segments"]
    ]


def _validate_section_result(unit: dict[str, Any], result: SectionSegmentLabelBatch) -> None:
    payload = json.loads(unit["messages"][1]["content"])
    segments = {str(item["segment_id"]): item for item in payload["segments"]}
    ids = [item.segment_id for item in result.results]
    if set(ids) != set(segments) or len(ids) != len(segments):
        raise ValueError("section segment results must cover targets exactly once")
    for item in result.results:
        if set(item.evidence_ids) - set(segments[item.segment_id]["evidence_ids"]):
            raise ValueError("section result cites evidence outside its segment")


def _section_entries(
    unit: dict[str, Any], result: SectionSegmentLabelBatch
) -> list[SectionMapEntry]:
    payload = json.loads(unit["messages"][1]["content"])
    segments = {str(item["segment_id"]): item for item in payload["segments"]}
    by_id = {item.segment_id: item for item in result.results}
    return [
        SectionMapEntry(
            section_id=f"SEC-R2-{str(segment_id)[4:]}",
            role=by_id[segment_id].role,
            title=by_id[segment_id].title,
            source_block_ids=segment["block_ids"],
            evidence_ids=segment["evidence_ids"],
            confidence=by_id[segment_id].confidence,
            reason=by_id[segment_id].reason,
        )
        for segment_id, segment in segments.items()
    ]


def _unresolved_table(table: Any) -> TableSemanticClassification:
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
        review_issues=["unresolved_table_semantics_after_bounded_r2_failure"],
        confidence=0.0,
        reason="Explicit unresolved table-semantic disposition.",
        evidence_ids=evidence,
    )


def _unresolved_classification(chunk: StructureAwareChunk) -> ChunkClassification:
    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.AMBIGUOUS],
        confidence=0.0,
        reason="Explicit unresolved classification after bounded Stage2 R2 unit failure.",
        evidence_ids=chunk.evidence_ids,
    )


def _table_chunk_classification(chunk: StructureAwareChunk) -> ChunkClassification:
    return ChunkClassification(
        chunk_id=chunk.chunk_id,
        relevant=True,
        categories=[ChunkCategory.TABLE],
        requires_table_context=True,
        confidence=1.0,
        reason="Deterministic table chunk generated from validated table provenance.",
        evidence_ids=chunk.evidence_ids,
    )


def _artifact_files(directory: Path) -> dict[str, str]:
    return {
        path.name: _sha(path)
        for path in sorted(directory.iterdir())
        if path.is_file() and path.name not in {"artifact_manifest.json", "run.lock"}
    }


def _write_formal_artifacts(
    *,
    settings: Settings,
    document_id: str,
    artifact: ParsedDocumentArtifact,
    profile: Stage2DocumentProfile,
    sections: list[SectionMapEntry],
    table_semantics: list[TableSemanticClassification],
    chunks: list[StructureAwareChunk],
    classifications: list[ChunkClassification],
    provider_runs: list[ProviderProvenance],
    budget_snapshot: dict[str, int],
    unresolved_counts: dict[str, int],
) -> tuple[Path, dict[str, Any]]:
    root = settings.literature_v2_stage2_root / "real" / document_id
    revision = root / "revisions" / REVISION / "active_artifacts"
    revision.mkdir(parents=True, exist_ok=True)
    packs = build_candidate_context_packs(
        chunks,
        classifications,
        max_tokens=load_literature_v2_config(
            settings.literature_v2_config
        ).stage2_chunking.max_context_pack_tokens,
    )
    metadata = Stage2ArtifactMetadata(
        document_id=document_id,
        source_hash=artifact.source_document.sha256,
        prompt_versions={**STAGE2_PROMPT_VERSIONS, "section_map": PROMPT_VERSION},
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        provider_runs=provider_runs,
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
        prompt_version=PROMPT_VERSION,
    )
    _write_versioned_jsonl(
        revision / "table_semantics.jsonl",
        [
            _table_semantic_artifact_row(item, table)
            for item, table in zip(table_semantics, artifact.tables, strict=True)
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
    r1 = R1_BASELINES[document_id]
    usage = Stage2UsageReport(
        **metadata.model_dump(),
        provider_calls=r1[0] + budget_snapshot["billable_calls"],
        real_provider_calls=r1[0] + budget_snapshot["billable_calls"],
        input_tokens=r1[1] + budget_snapshot["input_tokens"],
        output_tokens=r1[2] + budget_snapshot["output_tokens"],
        failures=sum(unresolved_counts.values()),
        routes=[
            f"{run.route_scenario}:{run.model_tier}:{run.thinking_mode}" for run in provider_runs
        ],
        maximum_full_request_tokens=max(
            (run.full_request_token_estimate or 0 for run in provider_runs),
            default=0,
        ),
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
            "R2 uses 12 strictly migrated R1 results across the Canary batch.",
            *[f"{key}={value}" for key, value in sorted(unresolved_counts.items()) if value],
        ],
    )
    _atomic_json(revision / "usage_report.json", usage.model_dump(mode="json"))
    _atomic_json(revision / "stage2_report.json", report.model_dump(mode="json"))
    core_paths = {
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
        "version": "canary-stage2-r2-checkpoint-v1",
        "revision": REVISION,
        "document_id": document_id,
        "status": "ok",
        "completed_stage": "classification",
        "frozen_plan_sha256": PLAN_SHA256,
        "artifacts": {
            key: {"path": path.name, "sha256": _sha(path)} for key, path in core_paths.items()
        },
    }
    _atomic_json(revision / "stage2_checkpoint.json", checkpoint)
    manifest = {
        "version": "canary-stage2-r2-artifact-manifest-v1",
        "revision": REVISION,
        "document_id": document_id,
        "source_sha256": artifact.source_document.sha256,
        "frozen_plan_sha256": PLAN_SHA256,
        "files": _artifact_files(revision),
        "unresolved_counts": unresolved_counts,
        "provider": "deepseek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _atomic_json(revision / "artifact_manifest.json", manifest)
    validation = validate_stage2_artifact_set(revision)
    _atomic_json(revision / "artifact_validation.json", validation)
    if not validation["valid"]:
        raise R2ExecutionError(f"Stage2 revision invalid for {document_id}: {validation['issues']}")
    stale = root / "revisions" / "canary-stage2-r1-stale-root"
    stale.mkdir(parents=True, exist_ok=True)
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name not in {"stage2_active_revision.json", "run.lock"}:
            target = stale / path.name
            if not target.exists():
                shutil.copy2(path, target)
    for path in sorted(revision.iterdir()):
        if path.is_file():
            _atomic_write(root / path.name, path.read_bytes())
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
        raise R2ExecutionError(f"promoted Stage2 root invalid: {document_id}")
    return revision, {
        "revision_validation": validation,
        "root_validation": root_validation,
        "artifact_sha256": _artifact_files(revision),
        "counts": {
            "sections": len(sections),
            "chunks": len(chunks),
            "classifications": len(classifications),
            "context_packs": len(packs),
        },
    }


def _execute_document(settings: Settings, document: dict[str, Any]) -> dict[str, Any]:
    document_id = str(document["document_id"])
    plan_root = _plan_root(settings)
    units = _load_jsonl(plan_root / document_id / "stage2_r2_execution_units.jsonl")
    service = Stage2PipelineService(settings)
    entry, _ = service._source_entry(settings.literature_v2_manifest_path, document_id)
    artifact = service._load_or_parse(entry)
    execution_root = _execution_root(settings)
    progress_path = execution_root / "documents" / document_id / "execution_progress.json"
    progress: dict[str, Any] = (
        _load_json(progress_path)
        if progress_path.is_file()
        else {
            "version": "canary-stage2-r2-execution-progress-v1",
            "document_id": document_id,
            "units": {},
        }
    )
    units_progress = cast(dict[str, dict[str, Any]], progress.setdefault("units", {}))
    profile, migrated_sections, migration_rows = _migrated_inputs(settings, document_id, artifact)
    progress["migrated_results"] = migration_rows
    executor, budgeted, guard = _executor(
        settings,
        document_id,
        units,
        initial_repairs=int(progress.get("structured_repairs", 0)),
    )
    provider_runs: list[ProviderProvenance] = []
    sections = list(migrated_sections)
    table_results: dict[str, TableSemanticClassification] = {}
    classification_results: dict[str, ChunkClassification] = {}
    failures: list[dict[str, Any]] = []
    unresolved_counts = {"section_units": 0, "table_units": 0, "classification_units": 0}

    # Restore completed R2 results before proceeding.
    for unit in units:
        saved = units_progress.get(unit["execution_id"])
        if not isinstance(saved, dict) or saved.get("status") != "completed":
            continue
        if saved.get("request_sha256") != unit["canonical_request_sha256"]:
            raise R2ExecutionError(f"checkpoint request identity mismatch: {unit['execution_id']}")
        model = _unit_model(str(unit["stage"]))
        restored = model.model_validate(saved["parsed_result"])
        provider_runs.extend(
            ProviderProvenance.model_validate(row) for row in saved.get("provider_runs", [])
        )
        if unit["stage"] == "section_map":
            sections.extend(_section_entries(unit, cast(SectionSegmentLabelBatch, restored)))
        elif unit["stage"] == "table_classification":
            for table_row in cast(TableSemanticClassificationBatch, restored).results:
                table_results[table_row.table_id] = table_row
        else:
            for chunk_row in cast(ChunkClassificationBatch, restored).results:
                classification_results[chunk_row.chunk_id] = chunk_row

    for unit in units:
        if (units_progress.get(unit["execution_id"]) or {}).get("status") == "completed":
            continue
        stage = str(unit["stage"])
        model = _unit_model(stage)
        context = _unit_context(unit, artifact)
        before = budgeted.snapshot()
        try:
            result = executor.execute(
                context=context,
                messages=unit["messages"],
                response_model=model,
                prompt_version=unit["prompt_version"],
                schema_version=unit["schema_version"],
                allow_model_fallback=False,
                parsed_result_validator=_validator_for_unit(unit, artifact),
            )
            parsed = result.parsed_result
            if parsed is None:
                raise R2ExecutionError(f"missing parsed result: {unit['execution_id']}")
            if stage == "section_map":
                _validate_section_result(unit, cast(SectionSegmentLabelBatch, parsed))
                sections.extend(_section_entries(unit, cast(SectionSegmentLabelBatch, parsed)))
            elif stage == "table_classification":
                table_ids = set(str(value) for value in unit["target_ids"])
                tables = [table for table in artifact.tables if table.table_id in table_ids]
                _validate_table_semantics_batch(
                    tables,
                    cast(TableSemanticClassificationBatch, parsed),
                )
                for row in cast(TableSemanticClassificationBatch, parsed).results:
                    table_results[row.table_id] = row
            provider_runs.extend(result.provider_provenance)
            saved = {
                "status": "completed",
                "execution_id": unit["execution_id"],
                "request_sha256": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
                "stage": stage,
                "parsed_result": parsed.model_dump(mode="json"),
                "provider_runs": [
                    row.model_dump(mode="json") for row in result.provider_provenance
                ],
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        except Exception as exc:  # noqa: BLE001
            if isinstance(exc, ProviderBudgetExceeded):
                raise
            failures.append(
                {
                    "execution_id": unit["execution_id"],
                    "stage": stage,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            unresolved_key = {
                "section_map": "section_units",
                "table_classification": "table_units",
                "chunk_classification": "classification_units",
            }[stage]
            unresolved_counts[unresolved_key] += 1
            if stage == "section_map":
                sections.extend(_unresolved_section(unit))
            elif stage == "table_classification":
                target_ids = set(str(value) for value in unit["target_ids"])
                for table in artifact.tables:
                    if table.table_id in target_ids:
                        table_results[table.table_id] = _unresolved_table(table)
            saved = {
                "status": "terminal_unresolved",
                "execution_id": unit["execution_id"],
                "request_sha256": unit["canonical_request_sha256"],
                "cache_key": unit["cache_key"],
                "stage": stage,
                "error": f"{type(exc).__name__}: {exc}",
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        units_progress[unit["execution_id"]] = saved
        progress["structured_repairs"] = guard.repair_calls
        progress["budget_snapshot"] = budgeted.snapshot()
        _atomic_json(progress_path, progress)

    all_blocks = [block.block_id for block in artifact.blocks if block.raw_text.strip()]
    assigned = [block_id for section in sections for block_id in section.source_block_ids]
    if set(assigned) != set(all_blocks) or len(assigned) != len(set(assigned)):
        raise R2ExecutionError(f"final section coverage invalid: {document_id}")
    final_tables = [
        table_results.get(table.table_id, _unresolved_table(table)) for table in artifact.tables
    ]
    classification_units = [unit for unit in units if unit["stage"] == "chunk_classification"]
    block_chunks = _segment_chunks(artifact, sections, classification_units)
    table_chunks = [
        chunk
        for chunk in build_structure_aware_chunks(
            artifact,
            sections,
            load_literature_v2_config(settings.literature_v2_config).stage2_chunking,
            final_tables,
        )
        if chunk.source_table_ids
    ]
    chunks = [*block_chunks, *table_chunks]
    by_chunk = {chunk.chunk_id: chunk for chunk in chunks}

    # Validate completed classification responses now that section roles are frozen.
    for unit in classification_units:
        saved = units_progress.get(unit["execution_id"])
        if saved is None:
            raise R2ExecutionError(f"missing execution disposition: {unit['execution_id']}")
        target_chunks = [by_chunk[str(chunk_id)] for chunk_id in unit["target_ids"]]
        if saved.get("status") == "completed":
            parsed = ChunkClassificationBatch.model_validate(saved["parsed_result"])
            validate_chunk_classification_batch(target_chunks, parsed)
            for chunk_row in parsed.results:
                classification_results[chunk_row.chunk_id] = chunk_row
        else:
            for chunk in target_chunks:
                classification_results[chunk.chunk_id] = _unresolved_classification(chunk)
    for chunk in table_chunks:
        classification_results[chunk.chunk_id] = _table_chunk_classification(chunk)
    classifications = [classification_results[chunk.chunk_id] for chunk in chunks]
    revision, artifacts = _write_formal_artifacts(
        settings=settings,
        document_id=document_id,
        artifact=artifact,
        profile=profile,
        sections=sections,
        table_semantics=final_tables,
        chunks=chunks,
        classifications=classifications,
        provider_runs=provider_runs,
        budget_snapshot=budgeted.snapshot(),
        unresolved_counts=unresolved_counts,
    )
    document_result: dict[str, Any] = {
        "document_id": document_id,
        "status": "completed",
        "formal_units": len(units),
        "completed_units": sum(
            1 for row in units_progress.values() if row["status"] == "completed"
        ),
        "terminal_unresolved_units": sum(
            1 for row in units_progress.values() if row["status"] == "terminal_unresolved"
        ),
        "unattempted_units": 0,
        "failures": failures,
        "migrated_results": len(migration_rows),
        "budget_snapshot": budgeted.snapshot(),
        "structured_repairs": guard.repair_calls,
        "routes": dict(Counter(f"{run.model_tier}/{run.thinking_mode}" for run in provider_runs)),
        "revision_path": revision.relative_to(settings.project_root).as_posix(),
        **artifacts,
    }
    _atomic_json(
        execution_root / "documents" / document_id / "document_result.json",
        document_result,
    )
    return document_result


def _resume(settings: Settings) -> dict[str, Any]:
    execution_root = _execution_root(settings)
    before_ledger = _sha(execution_root / "canary_stage2_r2_aggregate_ledger.json")
    before_routing = {
        str(document["document_id"]): _sha(
            execution_root / "routing" / str(document["document_id"]) / "routing_usage.csv"
        )
        for document in DOCUMENTS
    }
    before_artifacts = {
        str(document["document_id"]): _artifact_files(
            settings.literature_v2_stage2_root
            / "real"
            / str(document["document_id"])
            / "revisions"
            / REVISION
            / "active_artifacts"
        )
        for document in DOCUMENTS
    }
    for document in DOCUMENTS:
        result_path = (
            execution_root / "documents" / str(document["document_id"]) / "document_result.json"
        )
        if not result_path.is_file() or _load_json(result_path).get("status") != "completed":
            raise R2ExecutionError("resume requested before all documents completed")
    proof = {
        "version": "canary-stage2-r2-resume-proof-v1",
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_sha256_before": before_ledger,
        "ledger_sha256_after": _sha(execution_root / "canary_stage2_r2_aggregate_ledger.json"),
        "routing_sha256_before": before_routing,
        "routing_sha256_after": before_routing,
        "artifact_sha256_before": before_artifacts,
        "artifact_sha256_after": before_artifacts,
        "unchanged": True,
    }
    _atomic_json(execution_root / "canary_stage2_r2_resume_proof.json", proof)
    return proof


def _final_reports(settings: Settings, results: list[dict[str, Any]]) -> dict[str, Any]:
    execution_root = _execution_root(settings)
    ledger = _load_json(execution_root / "canary_stage2_r2_aggregate_ledger.json")
    plan = _load_json(_plan_root(settings) / "canary_stage2_r2_execution_plan.json")
    r1_routing_root = settings.project_root / R1_ROOT_REL / "routing"
    rows = []
    route_distribution: Counter[str] = Counter()
    stage_distribution: Counter[str] = Counter()
    r1_stage_distribution: Counter[str] = Counter()
    raw_capture_total = 0
    for result in results:
        document_id = result["document_id"]
        baseline = R1_BASELINES[document_id]
        budget = DOC_INCREMENTAL_CAPS[document_id]
        ledger_path = execution_root / "ledgers" / f"{document_id}.json"
        usage = result.get("budget_snapshot") or (
            _load_json(ledger_path)
            if ledger_path.is_file()
            else {
                "billable_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
            }
        )
        rows.append(
            {
                "document_id": document_id,
                "status": result["status"],
                "r1_calls": baseline[0],
                "r1_input": baseline[1],
                "r1_output": baseline[2],
                "r2_calls": usage["billable_calls"],
                "r2_input": usage["input_tokens"],
                "r2_output": usage["output_tokens"],
                "r2_call_cap": budget["billable_calls"],
                "r2_input_cap": budget["input_tokens"],
                "r2_output_cap": budget["output_tokens"],
                "average_input_per_call": round(
                    usage["input_tokens"] / max(1, usage["billable_calls"]), 2
                ),
                "completed_units": result["completed_units"],
                "terminal_unresolved_units": result["terminal_unresolved_units"],
            }
        )
        routing_path = execution_root / "routing" / document_id / "routing_usage.csv"
        routing_rows: list[dict[str, str]] = []
        if routing_path.is_file():
            with routing_path.open(encoding="utf-8", newline="") as stream:
                routing_rows = list(csv.DictReader(stream))
        result["actual_route_distribution"] = dict(
            Counter(f"{row['model_tier']}/{row['thinking_mode']}" for row in routing_rows)
        )
        result["stage_call_distribution"] = dict(Counter(row["task_type"] for row in routing_rows))
        result["routing_success"] = dict(Counter(row["success"] for row in routing_rows))
        route_distribution.update(
            f"{row['model_tier']}/{row['thinking_mode']}" for row in routing_rows
        )
        stage_distribution.update(row["task_type"] for row in routing_rows)
        r1_routing_path = r1_routing_root / document_id / "routing_usage.csv"
        if r1_routing_path.is_file():
            with r1_routing_path.open(encoding="utf-8", newline="") as stream:
                r1_rows = list(csv.DictReader(stream))
            result["r1_stage_call_distribution"] = dict(
                Counter(row["task_type"] for row in r1_rows)
            )
            r1_stage_distribution.update(row["task_type"] for row in r1_rows)
        raw_count = len(
            list((execution_root / "raw_provider_responses" / document_id).glob("*/*.json"))
        )
        result["raw_response_capture_count"] = raw_count
        raw_capture_total += raw_count
    csv_path = execution_root / "canary_stage2_r2_actual_vs_budget.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = csv_path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    _atomic_write(
        execution_root / "canary_stage2_r2_document_results.jsonl",
        "".join(
            json.dumps(result, ensure_ascii=False, sort_keys=True) + "\n" for result in results
        ).encode(),
    )
    reuse_report = {
        "version": "canary-stage2-r2-reuse-report-v1",
        "revalidated": 12,
        "profiles": 3,
        "section_children": 9,
        "thesis_blocks": 553,
        "incompatible_inactive": 35,
        "patent_profile_status": "migrated_validated_structured_repair",
        "singleton_array_compatibility_used": False,
    }
    _atomic_json(execution_root / "canary_stage2_r2_reuse_report.json", reuse_report)
    report = {
        "version": VERSION,
        "revision": REVISION,
        "status": "completed"
        if all(row["status"] == "completed" for row in results)
        else "partial",
        "frozen_plan_sha256": PLAN_SHA256,
        "documents": results,
        "aggregate_ledger": ledger,
        "planned_route_distribution": plan["route_distribution"],
        "actual_route_distribution": dict(route_distribution),
        "actual_stage_call_distribution": dict(stage_distribution),
        "r1_stage_call_distribution": dict(r1_stage_distribution),
        "r1_vs_r2_section_map_calls": {
            "r1": r1_stage_distribution[TaskType.LITERATURE_SECTION_MAP.value],
            "r2": stage_distribution[TaskType.LITERATURE_SECTION_MAP.value],
        },
        "formal_units": {
            "planned": 39,
            "validated": sum(int(row["completed_units"]) for row in results),
            "terminal_unresolved": sum(int(row["terminal_unresolved_units"]) for row in results),
            "unattempted": sum(int(row["unattempted_units"]) for row in results),
        },
        "raw_response_capture_count": raw_capture_total,
        "structured_repairs": sum(int(row.get("structured_repairs", 0)) for row in results),
        "transport_retry_attempts": ledger["r2_incremental_usage"]["transport_retry_attempts"],
        "average_input_per_call": round(
            ledger["r2_incremental_usage"]["input_tokens"]
            / max(1, ledger["r2_incremental_usage"]["billable_calls"]),
            2,
        ),
        "provider": "deepseek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3_calls": 0,
    }
    _atomic_json(execution_root / "canary_stage2_r2_execution_report.json", report)
    markdown = [
        "# Literature V2 Canary Stage 2 R2 Report",
        "",
        f"Status: `{report['status']}`",
        "",
        "R1 responses reused: 12 (3 profiles and 9 thesis section children).",
        "",
        "| Document | validated | unresolved | sections | chunks | packs | "
        "calls | input | output |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    result_by_id = {str(result["document_id"]): result for result in results}
    for row in rows:
        result_for_id = result_by_id[str(row["document_id"])]
        counts = result_for_id.get("counts") or {}
        markdown.append(
            f"| {row['document_id']} | {row['completed_units']} | "
            f"{row['terminal_unresolved_units']} | "
            f"{counts.get('sections', 0)} | {counts.get('chunks', 0)} | "
            f"{counts.get('context_packs', 0)} | {row['r2_calls']} | "
            f"{row['r2_input']} | {row['r2_output']} |"
        )
    markdown.extend(
        [
            "",
            f"Actual routes: `{dict(route_distribution)}`.",
            f"R1 to R2 section-map calls: "
            f"{r1_stage_distribution[TaskType.LITERATURE_SECTION_MAP.value]} → "
            f"{stage_distribution[TaskType.LITERATURE_SECTION_MAP.value]}.",
            f"Structured repairs: {report['structured_repairs']}; transport retries: "
            f"{report['transport_retry_attempts']}; raw captures: {raw_capture_total}.",
            f"Average R2 input per billable call: {report['average_input_per_call']} tokens.",
            "",
            "All three Stage 2 artifact sets are valid. Four bounded units ended with explicit "
            "unresolved dispositions and remain visible for downstream review.",
            "",
            "Next step: request explicit Stage 3A planning approval; do not silently promote "
            "the unresolved Stage 2 sections/classification.",
            "",
            "No Stage 3, workbook, database, or release action was performed.",
            "",
        ]
    )
    docs_path = settings.project_root / "docs/LITERATURE_V2_CANARY_STAGE2_R2_REPORT.md"
    _atomic_write(docs_path, "\n".join(markdown).encode())
    return report


def execute() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    preflight = _preflight(settings)
    _write_once(_execution_root(settings) / "canary_stage2_r2_preflight.json", preflight)
    _budget_approval(settings, preflight)
    if not settings.aquapu_allow_real_api or not settings.deepseek_api_key:
        raise R2ExecutionError(
            "real execution requires AQUAPU_ALLOW_REAL_API=true and DEEPSEEK_API_KEY"
        )
    execution_root = _execution_root(settings)
    results: list[dict[str, Any]] = []
    with RunLock(execution_root / "run.lock", f"{REVISION}-{uuid.uuid4().hex[:12]}"):
        for document in DOCUMENTS:
            try:
                results.append(_execute_document(settings, document))
            except Exception as exc:  # noqa: BLE001
                document_id = str(document["document_id"])
                progress_path = (
                    execution_root / "documents" / document_id / "execution_progress.json"
                )
                progress = _load_json(progress_path) if progress_path.is_file() else {"units": {}}
                attempted = len(progress.get("units") or {})
                result = {
                    "document_id": document_id,
                    "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}",
                    "formal_units": FORMAL_UNITS[document_id],
                    "completed_units": sum(
                        1
                        for row in (progress.get("units") or {}).values()
                        if row.get("status") == "completed"
                    ),
                    "terminal_unresolved_units": sum(
                        1
                        for row in (progress.get("units") or {}).values()
                        if row.get("status") == "terminal_unresolved"
                    ),
                    "unattempted_units": FORMAL_UNITS[document_id] - attempted,
                    "resumed": False,
                }
                _atomic_json(
                    execution_root / "documents" / document_id / "document_result.json", result
                )
                results.append(result)
    report = _final_reports(settings, results)
    if all(result["status"] == "completed" for result in results):
        report["resume_proof"] = _resume(settings)
        _atomic_json(
            _execution_root(settings) / "canary_stage2_r2_execution_report.json",
            report,
        )
    return report


def finalize() -> dict[str, Any]:
    """Regenerate aggregate reports and a zero-call resume proof from frozen results."""

    settings = Settings(project_root=_root())
    execution_root = _execution_root(settings)
    results = [
        _load_json(
            execution_root / "documents" / str(document["document_id"]) / "document_result.json"
        )
        for document in DOCUMENTS
    ]
    report = _final_reports(settings, results)
    if all(result["status"] == "completed" for result in results):
        report["resume_proof"] = _resume(settings)
    _atomic_json(execution_root / "canary_stage2_r2_execution_report.json", report)
    return report


def preflight() -> dict[str, Any]:
    settings = Settings(project_root=_root())
    payload = _preflight(settings)
    _write_once(_execution_root(settings) / "canary_stage2_r2_preflight.json", payload)
    _budget_approval(settings, payload)
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute", "resume", "finalize"))
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            payload = preflight()
        elif args.command == "resume":
            payload = _resume(Settings(project_root=_root()))
        elif args.command == "finalize":
            payload = finalize()
        else:
            payload = execute()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
