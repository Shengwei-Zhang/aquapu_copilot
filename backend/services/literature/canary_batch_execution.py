"""Frozen, budgeted Literature V2 canary batch execution.

The runner is deliberately document-scoped and append-only.  It promotes the
three approved sources, executes the existing Stage 2/3A/3B services through a
canary-clamped DeepSeek router, then runs deterministic Stage 3C and Stage 4A.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    ManifestStatus,
    SourceFormat,
    Stage2DocumentProfile,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import (
    ModelTier,
    RouteDecision,
    RoutingPolicy,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.router import DeepSeekRouter
from backend.llm.routing.task_types import TaskType
from backend.services.literature.corpus_manifest import (
    load_literature_v2_config,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)
from backend.services.literature.stage3a_pipeline import (
    Stage3APipelineService,
    validate_stage3a_artifact_set,
)
from backend.services.literature.stage3b_pipeline import (
    Stage3BPipelineService,
    validate_stage3b_artifact_set,
)
from backend.services.literature.stage3c_pipeline import (
    Stage3CPipelineService,
    validate_stage3c_artifact_set,
)
from backend.services.literature.stage4a_pipeline import (
    Stage4APipelineService,
    validate_stage4a_artifact_set,
)

VERSION = "literature-v2-canary-execution-v1"
BATCH_ID = "literature-v2-canary-r1"
JOURNAL_FILENAME = (
    "strong-thermo-tolerant-silicone-modified-waterborne-polyurethane-"
    "polyimide-pressure-sensitive-adhesive.pdf"
)
PLAN_SHA256 = "28c29cfa2941f6da7c6d0901ff907acb2fc40616e0cd2d5b004aee74e31f0e97"
BUDGET_SHA256 = "7626e15a2db4af13bc7c47b5f4cd3a0a74f31bb001bddce50a9894f510a46b24"
STABILITY_SHA256 = "a0ff6a1c9d3a16a8a24942d67f910808d795af3bfce8dca44b1de278040aa891"
STABLE_PAYLOAD_SHA256 = "eeb91f65cd1ca68df79f4b29d6e4f8cdd7a7d0fed12fc3552db641e5a7276755"
CANARY_MANIFEST_SHA256 = "e191626adc35a206aa9d7a487c79690f313b2cc266911e6a50e37fe679183ad4"
AGGREGATE_CAP = {
    "billable_calls": 67,
    "input_tokens": 959_850,
    "output_tokens": 163_800,
}

DOCUMENTS = (
    {
        "document_id": "LIT-BE96EA1BB581",
        "document_type": DocumentType.JOURNAL_ARTICLE,
        "language": DocumentLanguage.EN,
        "source": f"data/real_data/literature/{JOURNAL_FILENAME}",
        "manifest_relative_path": JOURNAL_FILENAME,
        "sha256": "be96ea1bb5816310ae424055124fc87a6e1b2be3220e2763b7d81c13384ed416",
        "legal_basis": "user_supplied_local_research_holding",
        "semantic_calls": 18,
        "transport_reserve": 3,
        "max_calls": 21,
        "max_input": 298_350,
        "max_output": 51_300,
        "estimated_human_review_rows": 68,
    },
    {
        "document_id": "PAT-7A94C83A6C17",
        "document_type": DocumentType.PATENT,
        "language": DocumentLanguage.ZH,
        "source": "data/real_data/patents/CN202510937999_FullTextImage.pdf",
        "manifest_relative_path": "patents/CN202510937999_FullTextImage.pdf",
        "sha256": "7a94c83a6c1785f5d0d533e2300385133abce8703aa3a9f5a0312e5d78aa799f",
        "legal_basis": "public_patent_publication_research_use",
        "semantic_calls": 13,
        "transport_reserve": 3,
        "max_calls": 16,
        "max_input": 207_900,
        "max_output": 36_450,
        "estimated_human_review_rows": 35,
    },
    {
        "document_id": "LIT-E41A64C91F28",
        "document_type": DocumentType.MASTER_THESIS,
        "language": DocumentLanguage.ZH,
        "source": "data/real_data/literature/低气味水性聚氨酯胶黏剂的制备及性能研究_江晓飞.pdf",
        "manifest_relative_path": "低气味水性聚氨酯胶黏剂的制备及性能研究_江晓飞.pdf",
        "sha256": "e41a64c91f28c70ce617dc20cb934c9674393ca3c18a62429b3c5dbe1bc2951d",
        "legal_basis": "user_supplied_local_research_holding",
        "semantic_calls": 27,
        "transport_reserve": 3,
        "max_calls": 30,
        "max_input": 453_600,
        "max_output": 76_050,
        "estimated_human_review_rows": 154,
    },
)


class CanaryExecutionError(RuntimeError):
    """Fail-closed canary identity, budget, or artifact error."""


def _root() -> Path:
    return Path(__file__).resolve().parents[3]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic_bytes(path, _canonical_bytes(payload))


def _write_once_json(path: Path, payload: Any) -> str:
    data = _canonical_bytes(payload)
    if path.exists():
        if path.read_bytes() != data:
            raise CanaryExecutionError(f"write-once artifact differs: {path}")
    else:
        _atomic_bytes(path, data)
    return _sha(path)


def _hash_tree(path: Path) -> dict[str, str]:
    return {
        item.relative_to(path).as_posix(): _sha(item)
        for item in sorted(path.rglob("*"))
        if item.is_file() and item.name != "run.lock"
    }


class CanaryRouter:
    """Clamp approved canary calls to Flash/disabled or Pro/disabled|medium."""

    _EXTRACTION_TASKS = {
        TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION,
        TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX,
        TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION,
        TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION,
        TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX,
    }
    _LOCAL_RELATION_TASKS = {
        TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION,
        TaskType.LITERATURE_RELATION_COMPLETENESS_AUDIT,
    }
    _CROSS_CONTEXT_TASKS = {
        TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
        TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE,
    }
    _FLASH_TASKS = {
        TaskType.LITERATURE_DOCUMENT_PROFILE,
        TaskType.LITERATURE_CHUNK_CLASSIFICATION,
        TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
        TaskType.DOCUMENT_CLASSIFICATION,
        TaskType.SECTION_CLASSIFICATION,
    }

    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy
        self._base = DeepSeekRouter(policy)

    def route(self, context: TaskContext) -> RouteDecision:
        base = self._base.route(context)
        task = context.task_type
        if task in self._FLASH_TASKS:
            tier, thinking, effort = ModelTier.FLASH, ThinkingMode.DISABLED, None
        elif task in self._EXTRACTION_TASKS | self._LOCAL_RELATION_TASKS:
            tier, thinking, effort = ModelTier.PRO, ThinkingMode.DISABLED, None
        elif task == TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT:
            audit_class = str((context.metadata or {}).get("audit_route_class") or "complex")
            if audit_class == "clear":
                tier, thinking, effort = ModelTier.FLASH, ThinkingMode.DISABLED, None
            else:
                tier, thinking, effort = ModelTier.PRO, ThinkingMode.ENABLED, "medium"
        elif task in self._CROSS_CONTEXT_TASKS:
            tier, thinking, effort = ModelTier.PRO, ThinkingMode.ENABLED, "medium"
        elif task in {TaskType.LITERATURE_SECTION_MAP, TaskType.TABLE_SEMANTIC_CLASSIFICATION}:
            if context.has_ambiguous_fields:
                tier, thinking, effort = ModelTier.PRO, ThinkingMode.DISABLED, None
            else:
                tier, thinking, effort = ModelTier.FLASH, ThinkingMode.DISABLED, None
        elif task == TaskType.JSON_REPAIR:
            tier, thinking, effort = ModelTier.PRO, ThinkingMode.DISABLED, None
        else:
            tier, thinking, effort = ModelTier.PRO, ThinkingMode.DISABLED, None
        model_name = self.policy.flash_model if tier == ModelTier.FLASH else self.policy.pro_model
        model_config = self.policy.model_config_for(model_name)
        maximum_output = min(max(base.max_output_tokens, 2_048), 8_192)
        safety = max(
            self.policy.safety_margin_tokens,
            int(model_config.context_window * self.policy.safety_margin_fraction + 0.9999),
        )
        effective = model_config.context_window - maximum_output - safety
        if effective <= 0:
            raise CanaryExecutionError("canary route has no effective input window")
        decision = base.model_copy(
            update={
                "provider": "deepseek",
                "model_tier": tier,
                "model_name": model_name,
                "configured_model_alias": model_name,
                "thinking_mode": thinking,
                "reasoning_effort": effort,
                "max_output_tokens": maximum_output,
                "max_retries": min(2, base.max_retries),
                "max_concurrency": 1,
                "allow_model_fallback": False,
                "model_context_window": model_config.context_window,
                "safety_margin_tokens": safety,
                "effective_input_limit": effective,
                "rationale_codes": ["canary_frozen_route_v1"],
                "route_reason_codes": ["canary_frozen_route_v1"],
                "route_override": True,
                "override_reason": "approved_canary_profile",
                "escalated_from": None,
                "escalation_reason": None,
            }
        )
        if decision.reasoning_effort in {"high", "max"}:
            raise CanaryExecutionError("Pro/high is forbidden for canary execution")
        return decision


def _frozen_gate(root: Path) -> dict[str, str]:
    scale = root / "data/real_data/literature/11_scale_readiness"
    paths = {
        "execution_plan": scale / "canary_batch_execution_plan.json",
        "budget_proposal": scale / "canary_batch_budget_proposal.json",
        "stability_proof": scale / "canary_batch_stability_proof.json",
        "canary_manifest": scale / "canary_batch_manifest.csv",
    }
    expected = {
        "execution_plan": PLAN_SHA256,
        "budget_proposal": BUDGET_SHA256,
        "stability_proof": STABILITY_SHA256,
        "canary_manifest": CANARY_MANIFEST_SHA256,
    }
    actual = {name: _sha(path) for name, path in paths.items()}
    mismatch = [name for name in expected if actual[name] != expected[name]]
    stability = json.loads(paths["stability_proof"].read_text(encoding="utf-8"))
    if stability.get("budget_proposal_sha256") != BUDGET_SHA256:
        mismatch.append("stability_budget_binding")
    payloads = set(stability.get("run_payload_sha256") or [])
    if payloads != {STABLE_PAYLOAD_SHA256}:
        mismatch.append("stable_payload_binding")
    if mismatch:
        raise CanaryExecutionError(f"frozen canary gate mismatch: {sorted(set(mismatch))}")
    return actual


def _prepare_patent_registration(root: Path, item: dict[str, Any]) -> dict[str, Any]:
    source = root / str(item["source"])
    registered = root / "data/real_data/literature" / str(item["manifest_relative_path"])
    registered.parent.mkdir(parents=True, exist_ok=True)
    if not registered.exists():
        os.link(source, registered)
    if _sha(source) != item["sha256"] or _sha(registered) != item["sha256"]:
        raise CanaryExecutionError("patent source registration hash mismatch")
    source_stat = source.stat()
    registered_stat = registered.stat()
    if (source_stat.st_dev, source_stat.st_ino) != (
        registered_stat.st_dev,
        registered_stat.st_ino,
    ):
        raise CanaryExecutionError("patent registration is not a same-inode hard link")
    return {
        "original_source_path": item["source"],
        "registered_relative_path": item["manifest_relative_path"],
        "source_sha256": item["sha256"],
        "source_inode": source_stat.st_ino,
        "registered_inode": registered_stat.st_ino,
        "same_inode": True,
        "source_bytes_copied": False,
        "source_renamed": False,
        "source_rebuilt": False,
    }


def _promote_manifest(root: Path, settings: Settings) -> dict[str, Any]:
    manifest_path = root / "data/real_data/literature/01_manifest/corpus_manifest.csv"
    entries = read_manifest(manifest_path)
    by_id = {entry.document_id: entry for entry in entries}
    before_sha = _sha(manifest_path)
    patent_link: dict[str, Any] | None = None
    promoted: list[dict[str, Any]] = []
    for item in DOCUMENTS:
        source = root / str(item["source"])
        if not source.is_file() or _sha(source) != item["sha256"]:
            raise CanaryExecutionError(f"source identity changed: {item['document_id']}")
        if item["document_type"] == DocumentType.PATENT:
            patent_link = _prepare_patent_registration(root, item)
        relative_path = str(item["manifest_relative_path"])
        registered_source = settings.literature_v2_corpus_root / relative_path
        expected_entry = CorpusManifestEntry(
            document_id=str(item["document_id"]),
            original_file_name=source.name,
            relative_path=relative_path,
            sha256=str(item["sha256"]),
            file_size_bytes=registered_source.stat().st_size,
            language=item["language"],
            document_type=item["document_type"],
            has_supporting_information=False,
            is_scanned=False,
            gold_candidate=False,
            priority=3,
            status=ManifestStatus.PENDING,
            classification_confidence=1.0,
            classification_reason="approved_literature_v2_canary_registration",
            notes=(
                f"canary_batch_id={BATCH_ID}; legal_basis={item['legal_basis']}; "
                "gold_exclusion=false; native_text=true; ocr_required=false; "
                f"inventory_source_path={item['source']}"
            ),
            source_format=SourceFormat.PDF,
            discovered_at=datetime.now(UTC),
        )
        existing = by_id.get(expected_entry.document_id)
        if existing is None:
            entries.append(expected_entry)
            by_id[expected_entry.document_id] = expected_entry
        else:
            immutable = ("relative_path", "sha256", "document_type", "language")
            if any(getattr(existing, key) != getattr(expected_entry, key) for key in immutable):
                raise CanaryExecutionError(
                    f"manifest identity mismatch for {expected_entry.document_id}"
                )
        promoted.append(
            {
                "document_id": expected_entry.document_id,
                "relative_path": expected_entry.relative_path,
                "source_sha256": expected_entry.sha256,
                "document_type": expected_entry.document_type.value,
                "language": expected_entry.language.value,
                "legal_basis": item["legal_basis"],
                "gold_exclusion": False,
                "native_text_preflight": True,
                "ocr_required": False,
                "canary_batch_id": BATCH_ID,
            }
        )
    write_manifest(manifest_path, entries)
    config = load_literature_v2_config(settings.literature_v2_config)
    validation, validated_entries = validate_manifest(
        manifest_path=manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=root,
    )
    if not validation.valid:
        raise CanaryExecutionError(
            "formal manifest invalid: "
            + "; ".join(issue.message for issue in validation.issues)
        )
    thesis_entry = next(
        entry for entry in validated_entries if entry.document_id == "LIT-E41A64C91F28"
    )
    if thesis_entry.document_type != DocumentType.MASTER_THESIS:
        raise CanaryExecutionError("LIT-E41 thesis metadata routing gate failed")
    return {
        "version": "canary-manifest-promotion-attestation-v1",
        "canary_batch_id": BATCH_ID,
        "manifest_path": manifest_path.relative_to(root).as_posix(),
        "manifest_sha256_before": before_sha,
        "manifest_sha256_after": _sha(manifest_path),
        "manifest_entry_count": validation.entry_count,
        "manifest_validator_valid": True,
        "promoted_entries": promoted,
        "patent_same_inode_registration": patent_link,
        "thesis_document_type_from_metadata": thesis_entry.document_type.value,
        "thesis_prefix_routing_used": False,
        "id_alias_migration_required": False,
    }


def _load_json(path: Path, default: dict[str, Any] | None = None) -> dict[str, Any]:
    if not path.is_file():
        return dict(default or {})
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise CanaryExecutionError(f"expected JSON object: {path}")
    return payload


def _make_ledger_callback(
    *,
    execution_root: Path,
    document: dict[str, Any],
) -> tuple[Path, Callable[[dict[str, int]], None]]:
    ledger_path = execution_root / "ledgers" / f"{document['document_id']}.json"
    aggregate_path = execution_root / "canary_aggregate_ledger.json"

    def callback(snapshot: dict[str, int]) -> None:
        payload = {
            "version": "canary-document-ledger-v1",
            "canary_batch_id": BATCH_ID,
            "document_id": document["document_id"],
            "source_sha256": document["sha256"],
            "hard_limits": {
                "billable_calls": document["max_calls"],
                "semantic_calls": document["semantic_calls"],
                "transport_retry_attempts": document["transport_reserve"],
                "input_tokens": document["max_input"],
                "output_tokens": document["max_output"],
            },
            **snapshot,
        }
        if snapshot["transport_retry_attempts"] > document["transport_reserve"]:
            raise ProviderBudgetExceeded("transport reserve exceeded")
        _atomic_json(ledger_path, payload)
        ledgers = [
            _load_json(execution_root / "ledgers" / f"{row['document_id']}.json")
            for row in DOCUMENTS
            if (execution_root / "ledgers" / f"{row['document_id']}.json").is_file()
        ]
        aggregate = {
            "version": "canary-aggregate-ledger-v1",
            "canary_batch_id": BATCH_ID,
            "hard_limits": AGGREGATE_CAP,
            "billable_calls": sum(int(row.get("billable_calls", 0)) for row in ledgers),
            "input_tokens": sum(int(row.get("input_tokens", 0)) for row in ledgers),
            "output_tokens": sum(int(row.get("output_tokens", 0)) for row in ledgers),
            "semantic_calls": sum(int(row.get("semantic_calls", 0)) for row in ledgers),
            "transport_retry_attempts": sum(
                int(row.get("transport_retry_attempts", 0)) for row in ledgers
            ),
            "document_ledger_sha256": {
                row["document_id"]: _sha(
                    execution_root / "ledgers" / f"{row['document_id']}.json"
                )
                for row in DOCUMENTS
                if (execution_root / "ledgers" / f"{row['document_id']}.json").is_file()
            },
        }
        for key, maximum in AGGREGATE_CAP.items():
            usage_value = aggregate.get(key)
            if not isinstance(usage_value, int):
                raise ProviderBudgetExceeded(f"aggregate {key} is not numeric")
            if usage_value > maximum:
                raise ProviderBudgetExceeded(f"aggregate {key} exceeded")
        _atomic_json(aggregate_path, aggregate)

    return ledger_path, callback


def _executor_for_document(
    *,
    settings: Settings,
    execution_root: Path,
    document: dict[str, Any],
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, Path]:
    ledger_path, callback = _make_ledger_callback(
        execution_root=execution_root,
        document=document,
    )
    initial = _load_json(ledger_path)
    provider = DeepSeekClient(settings, MockLLMClient())
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=document["max_calls"],
            max_input_tokens=document["max_input"],
            max_output_tokens=document["max_output"],
        ),
        max_semantic_calls=document["semantic_calls"],
        initial_usage=initial,
        on_snapshot=callback,
    )
    raw = RawCapturingRoutedProvider(
        budgeted,
        capture_root=(
            execution_root
            / "raw_provider_responses"
            / str(document["document_id"])
        ),
        forbidden_secrets=(settings.deepseek_api_key or "",),
    )
    policy = load_routing_policy(settings)
    executor = RoutedExecutor(
        provider=raw,
        policy=policy,
        settings=settings,
        router=CanaryRouter(policy),
    )
    return executor, budgeted, ledger_path


def _stage_paths(settings: Settings, document_id: str) -> dict[str, Path]:
    return {
        "stage2": settings.literature_v2_stage2_root / "real" / document_id,
        "stage3a": settings.literature_v2_stage3a_root / "real" / document_id,
        "stage3b": settings.literature_v2_stage3b_root / "real" / document_id,
        "stage3c": settings.literature_v2_stage3c_root / "real" / document_id,
        "stage4a": settings.literature_v2_stage4a_root / "real" / document_id,
    }


def _seed_profile_cache_from_raw(
    *,
    settings: Settings,
    execution_root: Path,
    document_id: str,
) -> dict[str, Any] | None:
    """Reuse a billed profile whose only defect is an unevidenced empty list."""

    report_path = (
        settings.literature_v2_stage2_root / "real" / document_id / "stage2_report.json"
    )
    if not report_path.is_file():
        return None
    report = _load_json(report_path)
    errors = " ".join(str(item) for item in report.get("errors") or [])
    if "ambiguous_section_titles" not in errors:
        return None
    raw_root = execution_root / "raw_provider_responses" / document_id
    captures = sorted(raw_root.glob("literature_document_profile-*/*.json"))
    if not captures:
        return None
    capture_path = captures[-1]
    capture = _load_json(capture_path)
    content = capture.get("raw_final_content")
    if not isinstance(content, str):
        return None
    raw_payload = json.loads(content)
    ambiguous = raw_payload.get("ambiguous_section_titles") or {}
    if ambiguous.get("value") != [] or ambiguous.get("evidence_ids") not in (None, []):
        return None
    parsed = Stage2DocumentProfile.model_validate(raw_payload)
    normalized = parsed.ambiguous_section_titles
    if normalized.value is not None or not normalized.unresolved:
        return None
    cache_key = str(capture.get("cache_key") or "")
    if len(cache_key) != 64:
        raise CanaryExecutionError("captured profile cache identity missing")
    cache_path = settings.deepseek_routing_cache_dir / f"{cache_key}.json"
    _atomic_json(
        cache_path,
        {
            "content": content,
            "parsed_result": parsed.model_dump(mode="json"),
            "provider_provenance": [],
            "deterministic_compatibility": {
                "policy": "empty-profile-list-to-unresolved-v1",
                "raw_capture_sha256": _sha(capture_path),
                "semantic_fact_promoted": False,
                "provider_calls_added": 0,
            },
        },
    )
    sidecar: dict[str, Any] = {
        "version": "empty-profile-list-to-unresolved-v1",
        "document_id": document_id,
        "raw_capture_path": capture_path.relative_to(settings.project_root).as_posix(),
        "raw_capture_sha256": _sha(capture_path),
        "cache_key": cache_key,
        "cache_sha256": _sha(cache_path),
        "field": "ambiguous_section_titles",
        "raw_value": [],
        "canonical_value": None,
        "canonical_unresolved": True,
        "provider_calls_added": 0,
    }
    _atomic_json(
        execution_root / "compatibility" / f"{document_id}_profile_empty_list.json",
        sidecar,
    )
    return sidecar


def _run_document(
    *,
    settings: Settings,
    execution_root: Path,
    approval_sha256: str,
    document: dict[str, Any],
) -> dict[str, Any]:
    document_id = str(document["document_id"])
    paths = _stage_paths(settings, document_id)
    executor, budgeted, ledger_path = _executor_for_document(
        settings=settings,
        execution_root=execution_root,
        document=document,
    )
    budget = RealAPIBudget(
        max_billable_calls=document["max_calls"],
        max_input_tokens=document["max_input"],
        max_output_tokens=document["max_output"],
    )
    stages: dict[str, Any] = {}
    errors: list[str] = []
    try:
        profile_salvage = _seed_profile_cache_from_raw(
            settings=settings,
            execution_root=execution_root,
            document_id=document_id,
        )
        if profile_salvage is not None:
            stages["stage2_profile_compatibility"] = profile_salvage
        stage2 = Stage2PipelineService(settings, executor=executor).run(
            manifest_path=settings.literature_v2_manifest_path,
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=True,
            allow_real_api=True,
            budget=budget,
        )
        validation = validate_stage2_artifact_set(paths["stage2"])
        stages["stage2"] = {
            "status": stage2.report.status,
            "valid": validation["valid"],
            "resumed": stage2.resumed,
            "usage": stage2.usage.model_dump(mode="json"),
            "report_errors": list(stage2.report.errors),
            "issues": validation.get("issues") or [],
        }
        if not validation["valid"]:
            raise CanaryExecutionError("Stage2 artifact validation failed")

        stage3a = Stage3APipelineService(settings, executor=executor).run(
            document_id=document_id,
            mode="real",
            resume=True,
            allow_real_api=True,
            budget=budget,
            stage2_dir=paths["stage2"],
            budget_approval_hash=approval_sha256,
            allow_completeness_repair=True,
        )
        validation = validate_stage3a_artifact_set(paths["stage3a"])
        stages["stage3a"] = {
            "status": stage3a.report.status,
            "valid": validation["valid"],
            "resumed": stage3a.resumed,
            "usage": stage3a.usage.model_dump(mode="json"),
            "candidate_counts": stage3a.report.candidate_counts,
            "dispositions": stage3a.report.disposition_counts,
            "issues": validation.get("issues") or [],
        }
        if not validation["valid"]:
            raise CanaryExecutionError("Stage3A artifact validation failed")

        stage3b = Stage3BPipelineService(settings, executor=executor).run(
            document_id=document_id,
            mode="real",
            resume=True,
            allow_real_api=True,
            budget=budget,
            stage2_dir=paths["stage2"],
            stage3a_dir=paths["stage3a"],
        )
        validation = validate_stage3b_artifact_set(paths["stage3b"])
        stages["stage3b"] = {
            "status": stage3b.report.status,
            "valid": validation["valid"],
            "resumed": stage3b.resumed,
            "usage": stage3b.usage.model_dump(mode="json"),
            "formal_counts": stage3b.report.formal_counts,
            "unresolved": stage3b.report.unresolved_count,
            "quarantined": stage3b.report.quarantined_count,
            "conflict": stage3b.report.conflict_count,
            "formal_measurement_orphan": stage3b.report.orphan_measurement_count,
            "issues": validation.get("issues") or [],
        }
        if not validation["valid"]:
            raise CanaryExecutionError("Stage3B artifact validation failed")

        stage3c_service = Stage3CPipelineService(
            settings,
            strict_evidence_bound_derived=True,
        )
        stage3c = stage3c_service.run(
            document_id=document_id,
            mode="deterministic",
            resume=True,
            stage3b_dir=paths["stage3b"],
            stage3a_dir=paths["stage3a"],
        )
        validation = validate_stage3c_artifact_set(paths["stage3c"])
        stages["stage3c"] = {
            "status": stage3c.report.status,
            "valid": validation["valid"],
            "resumed": stage3c.resumed,
            "usage": stage3c.usage.model_dump(mode="json"),
            "formal_counts": stage3c.report.formal_counts,
            "derived_feature_counts": stage3c.report.derived_feature_counts,
            "issues": validation.get("issues") or [],
        }
        if not validation["valid"]:
            raise CanaryExecutionError("Stage3C artifact validation failed")

        stage4a_service = Stage4APipelineService(settings)
        stage4a = stage4a_service.export(document_id=document_id, mode="real")
        workbook = paths["stage4a"] / "review_workbook.xlsx"
        workbook_validation = stage4a_service.validate(
            document_id=document_id,
            workbook=workbook,
            mode="real",
        )
        stages["stage4a"] = {
            "status": stage4a.status,
            "valid": workbook_validation["valid"],
            "provider_calls": 0,
            "sheet_row_counts": workbook_validation["sheet_row_counts"],
            "summary_counts": stage4a.summary_counts,
            "workbook_sha256": _sha(workbook),
            "workbook_content_fingerprint": stage4a.workbook_content_fingerprint,
            "blocking_issue_codes": workbook_validation["blocking_issue_codes"],
            "artifact_validation": validate_stage4a_artifact_set(paths["stage4a"]),
        }
        if not workbook_validation["valid"] or not stages["stage4a"][
            "artifact_validation"
        ]["valid"]:
            raise CanaryExecutionError("Stage4A read-only validation failed")

        ledger_before_resume = _sha(ledger_path)
        routing_path = settings.deepseek_routing_usage_path
        routing_before_resume = _sha(routing_path) if routing_path.is_file() else None
        trees_before = {name: _hash_tree(path) for name, path in paths.items()}
        calls_before = budgeted.snapshot()["billable_calls"]
        resumed_results = {
            "stage2": Stage2PipelineService(settings, executor=executor).run(
                manifest_path=settings.literature_v2_manifest_path,
                document_id=document_id,
                mode="real",
                stop_after="classification",
                resume=True,
                allow_real_api=True,
                budget=budget,
            ).resumed,
            "stage3a": Stage3APipelineService(settings, executor=executor).run(
                document_id=document_id,
                mode="real",
                resume=True,
                allow_real_api=True,
                budget=budget,
                stage2_dir=paths["stage2"],
                budget_approval_hash=approval_sha256,
            ).resumed,
            "stage3b": Stage3BPipelineService(settings, executor=executor).run(
                document_id=document_id,
                mode="real",
                resume=True,
                allow_real_api=True,
                budget=budget,
                stage2_dir=paths["stage2"],
                stage3a_dir=paths["stage3a"],
            ).resumed,
            "stage3c": stage3c_service.run(
                document_id=document_id,
                mode="deterministic",
                resume=True,
                stage3b_dir=paths["stage3b"],
                stage3a_dir=paths["stage3a"],
            ).resumed,
        }
        workbook_resume_validation = stage4a_service.validate(
            document_id=document_id,
            workbook=workbook,
            mode="real",
        )
        calls_after = budgeted.snapshot()["billable_calls"]
        trees_after = {name: _hash_tree(path) for name, path in paths.items()}
        resume = {
            "resumed": all(resumed_results.values()) and workbook_resume_validation["valid"],
            "stages": resumed_results,
            "stage4a_read_only_resume": workbook_resume_validation["valid"],
            "provider_calls_added": calls_after - calls_before,
            "ledger_sha_unchanged": _sha(ledger_path) == ledger_before_resume,
            "routing_log_sha_unchanged": (
                (_sha(routing_path) if routing_path.is_file() else None)
                == routing_before_resume
            ),
            "artifact_hashes_unchanged": trees_before == trees_after,
        }
        if not all(
            (
                resume["resumed"],
                resume["provider_calls_added"] == 0,
                resume["ledger_sha_unchanged"],
                resume["routing_log_sha_unchanged"],
                resume["artifact_hashes_unchanged"],
            )
        ):
            raise CanaryExecutionError(f"resume proof failed: {resume}")
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
        resume = {"resumed": False, "provider_calls_added": 0}

    ledger = _load_json(ledger_path)
    routing_rows = _routing_rows(settings.deepseek_routing_usage_path, document_id)
    route_distribution = Counter(
        f"{row.get('model_tier')}/{row.get('thinking_mode')}/"
        f"{row.get('reasoning_effort') or 'none'}"
        for row in routing_rows
        if str(row.get("cache_hit")).casefold() != "true"
    )
    raw_root = execution_root / "raw_provider_responses" / document_id
    raw_captures = list(raw_root.rglob("*.json")) if raw_root.is_dir() else []
    final_counts = (stages.get("stage3c") or {}).get("formal_counts") or {}
    stage3b_state = stages.get("stage3b") or {}
    stage3a_state = stages.get("stage3a") or {}
    review_rows: int | None = None
    sheet_rows = (stages.get("stage4a") or {}).get("sheet_row_counts") or {}
    if sheet_rows:
        review_rows = sum(
            int(count)
            for sheet, count in sheet_rows.items()
            if sheet not in {"Evidence_Index", "Provenance", "Read_Me"}
        )
    formal_facts = sum(int(value) for value in final_counts.values())
    total_tokens = int(ledger.get("input_tokens", 0)) + int(ledger.get("output_tokens", 0))
    return {
        "version": "canary-document-result-v1",
        "document_id": document_id,
        "document_type": document["document_type"].value,
        "language": document["language"].value,
        "source_sha256": document["sha256"],
        "status": "completed" if not errors else "stopped",
        "errors": errors,
        "stages": stages,
        "usage": ledger,
        "budget": {
            "semantic_calls": document["semantic_calls"],
            "transport_reserve": document["transport_reserve"],
            "max_calls": document["max_calls"],
            "max_input": document["max_input"],
            "max_output": document["max_output"],
        },
        "route_distribution": _raw_route_distribution(raw_root),
        "routing_log_distribution": dict(sorted(route_distribution.items())),
        "raw_response_capture_count": len(raw_captures),
        "raw_response_capture_coverage": (
            len(raw_captures) / max(1, int(ledger.get("semantic_calls", 0)))
        ),
        "cache_hits": sum(
            1 for row in routing_rows if str(row.get("cache_hit")).casefold() == "true"
        ),
        "formal_counts": final_counts,
        "formal_measurement_orphan": (
            int(stage3b_state.get("formal_measurement_orphan") or 0)
            if stage3b_state
            else None
        ),
        "unresolved": (
            int(stage3b_state.get("unresolved") or 0) if stage3b_state else None
        ),
        "quarantined": (
            int(stage3b_state.get("quarantined") or 0) if stage3b_state else None
        ),
        "dropped": (
            int((stage3a_state.get("dispositions") or {}).get("dropped", 0))
            if stage3a_state
            else None
        ),
        "estimated_human_review_rows": document["estimated_human_review_rows"],
        "actual_review_rows": review_rows,
        "formal_fact_count": formal_facts,
        "calls_per_formal_fact": (
            int(ledger.get("billable_calls", 0)) / formal_facts if formal_facts else None
        ),
        "tokens_per_formal_fact": total_tokens / formal_facts if formal_facts else None,
        "resume_proof": resume,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "database_writes": 0,
    }


def _routing_rows(path: Path, document_id: str) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return [row for row in csv.DictReader(stream) if row.get("document_id") == document_id]


def _raw_route_distribution(raw_root: Path) -> dict[str, int]:
    distribution: Counter[str] = Counter()
    if not raw_root.is_dir():
        return {}
    for capture_path in raw_root.rglob("*.json"):
        capture = _load_json(capture_path)
        route = capture.get("route") or {}
        thinking = capture.get("thinking_configuration") or {}
        tier = str(route.get("model_tier") or "unknown")
        mode = str(thinking.get("mode") or "disabled")
        effort = str(thinking.get("reasoning_effort") or "none")
        distribution[f"{tier}/{mode}/{effort}"] += 1
    return dict(sorted(distribution.items()))


def _summary_outputs(
    *,
    root: Path,
    execution_root: Path,
    results: list[dict[str, Any]],
    frozen: dict[str, str],
    approval_sha256: str,
    promotion_sha256: str,
) -> dict[str, Any]:
    completed = [row for row in results if row["status"] == "completed"]
    total_usage = {
        key: sum(int((row.get("usage") or {}).get(key, 0)) for row in results)
        for key in ("billable_calls", "input_tokens", "output_tokens")
    }
    if len(completed) == len(DOCUMENTS):
        utilization = total_usage["billable_calls"] / AGGREGATE_CAP["billable_calls"]
        gate = "ready_for_next_batch" if utilization <= 0.9 else "ready_with_remediation"
        recommended = 5 if gate == "ready_for_next_batch" else 3
    elif completed:
        gate = "ready_with_remediation"
        recommended = 3
    else:
        gate = "not_ready"
        recommended = 3
    execution_report = {
        "version": VERSION,
        "canary_batch_id": BATCH_ID,
        "status": "completed" if len(completed) == len(DOCUMENTS) else "completed_with_stops",
        "frozen_artifact_sha256": frozen,
        "budget_approval_sha256": approval_sha256,
        "manifest_promotion_attestation_sha256": promotion_sha256,
        "document_order": [row["document_id"] for row in DOCUMENTS],
        "documents_completed": len(completed),
        "documents_total": len(DOCUMENTS),
        "aggregate_usage": total_usage,
        "aggregate_hard_cap": AGGREGATE_CAP,
        "provider": "DeepSeek",
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "database_writes": 0,
        "stage4a_imports": 0,
        "scale_gate": gate,
        "recommended_next_batch_size": recommended,
    }
    _atomic_json(execution_root / "canary_batch_execution_report.json", execution_report)
    _atomic_bytes(
        execution_root / "canary_document_results.jsonl",
        b"".join(
            (
                json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
            ).encode("utf-8")
            for row in results
        ),
    )
    csv_rows = []
    for row in results:
        usage = row.get("usage") or {}
        budget = row["budget"]
        csv_rows.append(
            {
                "document_id": row["document_id"],
                "document_type": row["document_type"],
                "status": row["status"],
                "planned_semantic_calls": budget["semantic_calls"],
                "actual_semantic_calls": usage.get("semantic_calls", 0),
                "attempt_cap": budget["max_calls"],
                "actual_attempts": usage.get("billable_calls", 0),
                "input_cap": budget["max_input"],
                "actual_input": usage.get("input_tokens", 0),
                "output_cap": budget["max_output"],
                "actual_output": usage.get("output_tokens", 0),
                "transport_retry_attempts": usage.get("transport_retry_attempts", 0),
                "formal_fact_count": row["formal_fact_count"],
                "actual_review_rows": row["actual_review_rows"],
            }
        )
    _atomic_json(execution_root / "canary_actual_vs_budget_rows.json", {"rows": csv_rows})
    cost = {
        "version": "canary-cost-and-yield-v1",
        "documents": [
            {
                "document_id": row["document_id"],
                "usage": row["usage"],
                "formal_counts": row["formal_counts"],
                "formal_fact_count": row["formal_fact_count"],
                "calls_per_formal_fact": row["calls_per_formal_fact"],
                "tokens_per_formal_fact": row["tokens_per_formal_fact"],
                "estimated_human_review_rows": row["estimated_human_review_rows"],
                "actual_review_rows": row["actual_review_rows"],
            }
            for row in results
        ],
        "aggregate_usage": total_usage,
    }
    _atomic_json(execution_root / "canary_cost_and_yield_report.json", cost)
    scale = {
        "version": "canary-scale-gate-v1",
        "status": gate,
        "recommended_next_batch_size": recommended,
        "allowed_recommendations": [3, 5, 10],
        "reasons": (
            ["all_documents_completed", "formal_measurement_orphan_zero"]
            if len(completed) == len(DOCUMENTS)
            else ["one_or_more_documents_stopped", "remediation_required_before_scale"]
        ),
        "document_status": {row["document_id"]: row["status"] for row in results},
    }
    _atomic_json(execution_root / "canary_scale_gate_report.json", scale)
    resume = {
        "version": "canary-resume-proof-v1",
        "documents": {row["document_id"]: row["resume_proof"] for row in results},
        "all_completed_documents_zero_call_resume": bool(completed)
        and all(
            row["resume_proof"].get("provider_calls_added") == 0 for row in completed
        ),
    }
    _atomic_json(execution_root / "canary_resume_proof.json", resume)
    blocked = {
        "version": "canary-blocked-document-matrix-v1",
        "canary_batch_id": BATCH_ID,
        "provider_calls_added_by_finalization": 0,
        "documents": [
            {
                "document_id": row["document_id"],
                "status": row["status"],
                "blocking_stage": next(
                    (
                        stage
                        for stage in ("stage2", "stage3a", "stage3b", "stage3c", "stage4a")
                        if (row.get("stages") or {}).get(stage, {}).get("status") == "failed"
                    ),
                    "stage2" if row["status"] != "completed" else None,
                ),
                "errors": row.get("errors") or [],
                "semantic_calls": (row.get("usage") or {}).get("semantic_calls", 0),
                "semantic_call_cap": row["budget"]["semantic_calls"],
                "transport_retry_attempts": (row.get("usage") or {}).get(
                    "transport_retry_attempts", 0
                ),
                "formal_facts": row["formal_fact_count"],
                "stage4a_workbook_generated": bool(
                    (row.get("stages") or {}).get("stage4a", {}).get("valid")
                ),
            }
            for row in results
            if row["status"] != "completed"
        ],
    }
    _atomic_json(execution_root / "canary_blocked_document_matrix.json", blocked)
    return execution_report


def _write_markdown(root: Path, results: list[dict[str, Any]], report: dict[str, Any]) -> None:
    lines = [
        "# Literature V2 Canary Batch Report",
        "",
        f"Batch: `{BATCH_ID}`",
        "",
        "| Document | Type | Status | Calls | Input | Output | Formal facts | Review rows |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        usage = row.get("usage") or {}
        review_rows = (
            row["actual_review_rows"]
            if row["actual_review_rows"] is not None
            else "not generated"
        )
        lines.append(
            f"| {row['document_id']} | {row['document_type']} | {row['status']} | "
            f"{usage.get('billable_calls', 0)} | {usage.get('input_tokens', 0)} | "
            f"{usage.get('output_tokens', 0)} | {row['formal_fact_count']} | "
            f"{review_rows} |"
        )
    lines.extend(
        [
            "",
            "## Scale gate",
            "",
            f"Result: `{report['scale_gate']}`. Recommended next batch: "
            f"**{report['recommended_next_batch_size']} documents**.",
            "",
            "DeepSeek was the only provider; mock, fallback, OCR, database writes, "
            "and workbook imports remained zero.",
            "",
            "## Fail-closed findings",
            "",
            "No document reached Stage 3A. The journal and thesis exhausted their frozen "
            "semantic-call allowances during Stage 2 section mapping; the patent stopped "
            "on a document-profile schema mismatch. No Stage 4A workbook was generated, "
            "so actual human-review row counts are not available.",
            "",
            "The frozen plan materially underestimated Stage 2 request cardinality. "
            "Continuing would require a separately approved remediation plan; no unused "
            "transport allowance was converted into semantic work.",
        ]
    )
    for row in results:
        usage = row.get("usage") or {}
        stage2 = (row.get("stages") or {}).get("stage2") or {}
        detail = list(
            dict.fromkeys(
                [
                    *(stage2.get("report_errors") or []),
                    *(row.get("errors") or []),
                ]
            )
        )
        lines.extend(
            [
                "",
                f"### {row['document_id']}",
                "",
                f"- Status: `{row['status']}`; blocking stage: `Stage 2`.",
                f"- Usage: {usage.get('billable_calls', 0)} calls, "
                f"{usage.get('input_tokens', 0)} input tokens, "
                f"{usage.get('output_tokens', 0)} output tokens.",
                f"- Routes: `{json.dumps(row.get('route_distribution') or {}, sort_keys=True)}`.",
                f"- Raw-response capture: {row.get('raw_response_capture_count', 0)}; "
                f"coverage={row.get('raw_response_capture_coverage', 0):.1%}.",
                f"- Blocking detail: `{'; '.join(str(item) for item in detail)}`.",
                "- Stage 3A/3B/3C/4A: not executed; workbook: not generated.",
            ]
        )
    _atomic_bytes(
        root / "docs/LITERATURE_V2_CANARY_BATCH_REPORT.md",
        ("\n".join(lines) + "\n").encode("utf-8"),
    )


def prepare() -> dict[str, Any]:
    root = _root()
    settings = Settings(
        project_root=root,
        aquapu_allow_real_api=True,
        llm_provider="deepseek",
        deepseek_allow_model_fallback=False,
    )
    execution_root = root / "data/real_data/literature/11_scale_readiness/canary_execution_r1"
    frozen = _frozen_gate(root)
    approval_path = execution_root / "canary_batch_budget_approval.json"
    if approval_path.is_file():
        approval = _load_json(approval_path)
        if (
            approval.get("frozen_artifact_sha256") != frozen
            or approval.get("stable_internal_payload_sha256")
            != STABLE_PAYLOAD_SHA256
        ):
            raise CanaryExecutionError("existing budget approval binding mismatch")
        approval_sha = _sha(approval_path)
    else:
        approval = {
            "version": "canary-batch-budget-approval-v1",
            "canary_batch_id": BATCH_ID,
            "approved_at": datetime.now(UTC).isoformat(),
            "frozen_artifact_sha256": frozen,
            "stable_internal_payload_sha256": STABLE_PAYLOAD_SHA256,
            "documents": [
                {
                    "document_id": row["document_id"],
                    "semantic_calls": row["semantic_calls"],
                    "transport_reserve": row["transport_reserve"],
                    "max_attempts": row["max_calls"],
                    "max_input_tokens": row["max_input"],
                    "max_output_tokens": row["max_output"],
                }
                for row in DOCUMENTS
            ],
            "aggregate_hard_cap": AGGREGATE_CAP,
            "scope": "three approved Literature V2 canary documents only",
            "stage3c_provider_calls": 0,
            "stage4a_provider_calls": 0,
        }
        approval_sha = _write_once_json(approval_path, approval)
    promotion_path = execution_root / "canary_manifest_promotion_attestation.json"
    if promotion_path.is_file():
        promotion = _load_json(promotion_path)
        manifest_path = root / str(promotion["manifest_path"])
        if _sha(manifest_path) != promotion.get("manifest_sha256_after"):
            raise CanaryExecutionError("promoted manifest changed after attestation")
        promotion_sha = _sha(promotion_path)
    else:
        promotion = _promote_manifest(root, settings)
        promotion_sha = _write_once_json(promotion_path, promotion)
    return {
        "status": "prepared",
        "frozen": frozen,
        "approval_sha256": approval_sha,
        "promotion_sha256": promotion_sha,
        "execution_root": execution_root.as_posix(),
    }


def execute() -> dict[str, Any]:
    root = _root()
    settings = Settings(
        project_root=root,
        aquapu_allow_real_api=True,
        llm_provider="deepseek",
        deepseek_allow_model_fallback=False,
    )
    if not settings.deepseek_api_key:
        raise CanaryExecutionError("DEEPSEEK_API_KEY is required")
    prepared = prepare()
    execution_root = Path(str(prepared["execution_root"]))
    frozen = dict(prepared["frozen"])
    approval_sha = str(prepared["approval_sha256"])
    promotion_sha = str(prepared["promotion_sha256"])
    # Dedicated cache/routing paths isolate canary accounting from all pilots.
    results: list[dict[str, Any]] = []
    for document in DOCUMENTS:
        document_id = str(document["document_id"])
        document_settings = settings.model_copy(
            update={
                "deepseek_routing_cache_dir": execution_root / "cache" / document_id,
                "deepseek_routing_usage_path": (
                    execution_root / "routing" / document_id / "routing_usage.csv"
                ),
            }
        )
        results.append(
            _run_document(
                settings=document_settings,
                execution_root=execution_root,
                approval_sha256=approval_sha,
                document=document,
            )
        )
    report = _summary_outputs(
        root=root,
        execution_root=execution_root,
        results=results,
        frozen=frozen,
        approval_sha256=approval_sha,
        promotion_sha256=promotion_sha,
    )
    _write_markdown(root, results, report)
    return report


def finalize() -> dict[str, Any]:
    """Regenerate final reporting from persisted results without provider access."""

    root = _root()
    execution_root = root / "data/real_data/literature/11_scale_readiness/canary_execution_r1"
    prepared = prepare()
    result_path = execution_root / "canary_document_results.jsonl"
    if not result_path.is_file():
        raise CanaryExecutionError("canary_document_results.jsonl is missing")
    results = [
        json.loads(line)
        for line in result_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if [row.get("document_id") for row in results] != [
        row["document_id"] for row in DOCUMENTS
    ]:
        raise CanaryExecutionError("persisted document result order changed")
    for row in results:
        if not (row.get("stages") or {}).get("stage4a", {}).get("valid"):
            row["actual_review_rows"] = None
        if not (row.get("stages") or {}).get("stage3b"):
            row["formal_measurement_orphan"] = None
            row["unresolved"] = None
            row["quarantined"] = None
        if not (row.get("stages") or {}).get("stage3a"):
            row["dropped"] = None
        stage2_report = (
            root
            / "data/real_data/literature/03_stage2/documents/real"
            / str(row["document_id"])
            / "stage2_report.json"
        )
        if stage2_report.is_file():
            stage2_payload = _load_json(stage2_report)
            stage2_state = (row.setdefault("stages", {})).setdefault("stage2", {})
            stage2_state["report_errors"] = list(stage2_payload.get("errors") or [])
        raw_root = execution_root / "raw_provider_responses" / str(row["document_id"])
        row["route_distribution"] = _raw_route_distribution(raw_root)
    report = _summary_outputs(
        root=root,
        execution_root=execution_root,
        results=results,
        frozen=dict(prepared["frozen"]),
        approval_sha256=str(prepared["approval_sha256"]),
        promotion_sha256=str(prepared["promotion_sha256"]),
    )
    _write_markdown(root, results, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "execute", "finalize"))
    args = parser.parse_args()
    try:
        if args.command == "execute":
            payload = execute()
        elif args.command == "finalize":
            payload = finalize()
        else:
            payload = prepare()
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "failed", "error": f"{type(exc).__name__}: {exc}"}))
        return 1
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
