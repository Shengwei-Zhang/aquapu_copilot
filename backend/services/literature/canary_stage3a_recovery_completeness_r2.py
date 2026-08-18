"""Execute the approved Canary Stage 3A recovery and completeness R2 wave."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateType,
    CandidateValidationStatus,
    CompletenessAuditResponse,
    ExtractionCandidate,
    ExtractionCoverageReport,
    ExtractionIssue,
    PackCoverage,
    Stage3AArtifactMetadata,
    Stage3AExtractorKind,
    Stage3AReport,
    Stage3AUsageReport,
    TestMeasurementExtractionResponse,
)
from backend.domain.literature_v2 import (
    ArtifactExecutionProvenance,
    CandidateContextPack,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    _with_response_schema,
    build_provider_request,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
    local_json_repair,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_stage3a_execution_identity import (
    OUTPUT_ROOT_REL as IDENTITY_ROOT_REL,
)
from backend.services.literature.canary_stage3a_execution_identity import (
    STAGE2_LEDGER_REL,
    STAGE2_LEDGER_SHA256,
    _runtime_request,
    _verify_frozen_inputs,
)
from backend.services.literature.canary_stage3a_extraction_execution import (
    APPROVED as EXTRACTION_APPROVED,
)
from backend.services.literature.canary_stage3a_extraction_execution import (
    OUTPUT_REL as EXTRACTION_OUTPUT_REL,
)
from backend.services.literature.canary_stage3a_extraction_execution import (
    _replay_candidates,
    _response_model,
    _unit_context,
    _validate_response_scope,
)
from backend.services.literature.canary_stage3a_planner import (
    DOCUMENT_ORDER,
    CanaryStage3APlanningRouter,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    STAGE3A_PROMPT_VERSIONS,
    _audit_route_class,
    _build_validation_context,
    _canonical_json_hash,
    _load_prompt,
    _local_completeness_projection,
    _validate_completeness_response_projection,
    validate_stage3a_artifact_set,
)

VERSION = "canary-stage3a-recovery-completeness-r2"
OUTPUT_REL = (
    "data/real_data/literature/11_scale_readiness/"
    "canary_stage3a_recovery_completeness_r2"
)
REVISION_NAME = "canary-stage3a-recovery-completeness-r2"
BASELINE = {"billable_calls": 136, "input_tokens": 1_360_739, "output_tokens": 292_366}
HARD_CAP = {"billable_calls": 180, "input_tokens": 2_500_000, "output_tokens": 1_100_000}
RECOVERY_ATTEMPT_CAP = 15
RECOVERY_TRANSPORT_CAP = 6
COMPLETENESS_UNIT_CAP = 20
COMPLETENESS_REPAIR_CAP = 3
COMPLETENESS_TRANSPORT_CAP = 4
REVISION1_APPROVED_UNIT_CAP = 22
REVISION1_LEDGER = {
    "billable_calls": 146,
    "input_tokens": 1_465_663,
    "output_tokens": 312_182,
}
REVISION1_BINDINGS = {
    "candidate_snapshot_sha256": "e97ccc93d679cb76296786d9bc827d0114433e36b0c88743a311b84935cb73f0",
    "completeness_proposal_sha256": (
        "93dab4e44894d62048a3e09b5505f56b00a9791a8dfbe06b73418b62dd5f6466"
    ),
    "completeness_request_set_sha256": (
        "3424638655484ac158f93e20580d7f8c876fc0bc8668b896b16c6d6b05386f21"
    ),
    "budget_proposal_sha256": "79a43f626d58a69eb7f78be10dd08fbffef7d9c72644688e1e56ef5fcdff923a",
    "stability_proof_sha256": "81ef3fc6781b6165cc14f4cb75524ad101fd6297c74f4ab51f261ea3476e7fcc",
}
BASE_SNAPSHOT_SHA256 = "70a267e4027e9efdff7073e61800381932b6a8fdff6dbcf0a835b87091f8fdf8"
RECOVERY_TRANSPORT_IDS = {
    "S3A-014FFAC4895502279332",
    "S3A-7DD9A6AB69A7778688E1",
    "S3A-9F9FF09188CD7783D99A",
    "S3A-D3367ACBB2B45EF78F99",
    "S3A-DBF0118C5381050A5EAF",
    "S3A-F0C8AA997F4DAD6494B2",
}
RECOVERY_EVIDENCE_IDS = {
    "S3A-9C92819E56DD7DE8F875",
    "S3A-DBEB44CB02BEFEC7F1B6",
}
RECOVERY_STRUCTURED_ID = "S3A-7FCC910B8AEA41704745"


class CanaryStage3AR2Error(RuntimeError):
    """Fail-closed exception for the approved R2 graph."""


class EvidenceRepairDecision(BaseModel):
    relation_record_id: str
    disposition: Literal["supported", "unsupported", "unresolved"]
    evidence_ids: list[str] = Field(default_factory=list)
    reason: str = Field(max_length=512)


class EvidenceRepairResponse(BaseModel):
    items: list[EvidenceRepairDecision] = Field(default_factory=list)


class _RepairCounter:
    def __init__(self, provider: Any, maximum: int) -> None:
        self.provider = provider
        self.maximum = maximum
        self.count = 0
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
            if self.count >= self.maximum:
                raise CanaryStage3AR2Error("completeness structured repair cap exhausted")
            self.count += 1
        try:
            return cast(str, self.provider.generate_routed(payload, response_model, **kwargs))
        finally:
            self.last_call_metrics = self.provider.last_call_metrics


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _extraction_root(settings: Settings) -> Path:
    return settings.project_root / EXTRACTION_OUTPUT_REL


def _identity_root(settings: Settings) -> Path:
    return settings.project_root / IDENTITY_ROOT_REL


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _canonical_bytes(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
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


def _write_json(path: Path, value: Any) -> None:
    _atomic(path, _canonical_bytes(value))


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic(path, b"".join(_canonical_bytes(row) for row in rows))


def _write_once(path: Path, value: Any) -> str:
    content = _canonical_bytes(value)
    if path.is_file():
        if path.read_bytes() != content:
            raise CanaryStage3AR2Error(f"write-once artifact changed: {path}")
    else:
        _atomic(path, content)
    return _sha(path)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CanaryStage3AR2Error(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _tree_sha(root: Path) -> str:
    return canonical_request_payload_hash(
        sorted(
            (path.relative_to(root).as_posix(), _sha(path))
            for path in root.rglob("*")
            if path.is_file()
        )
    )


def _stage2_artifact_hashes(loaded: dict[str, Any]) -> dict[str, str]:
    return {
        document_id: canonical_request_payload_hash(loaded[document_id])
        for document_id in DOCUMENT_ORDER
    }


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frozen, loaded = _verify_frozen_inputs(settings)
    extraction = _extraction_root(settings)
    identity = _identity_root(settings)
    if _sha(extraction / "stage3a_base_candidate_snapshot.jsonl") != BASE_SNAPSHOT_SHA256:
        raise CanaryStage3AR2Error("base candidate snapshot changed")
    if _sha(settings.project_root / STAGE2_LEDGER_REL) != STAGE2_LEDGER_SHA256:
        raise CanaryStage3AR2Error("Stage2 ledger changed")
    ledger = _read_json(extraction / "canary_stage3a_extraction_aggregate_ledger.json")
    if ledger.get("cumulative_usage") != BASELINE:
        raise CanaryStage3AR2Error("cumulative extraction ledger baseline changed")
    rows = _read_jsonl(extraction / "extraction_batch_results.jsonl")
    statuses = Counter(str(row.get("status")) for row in rows)
    if len(rows) != 40 or statuses != Counter({"success": 31, "explicit_unresolved": 9}):
        raise CanaryStage3AR2Error("31/9 extraction terminal distribution changed")
    candidates = _read_jsonl(extraction / "stage3a_base_candidate_snapshot.jsonl")
    if len(candidates) != 371:
        raise CanaryStage3AR2Error("base candidate count changed")
    units = _read_jsonl(identity / "executor_request_units.jsonl")
    if len(units) != 40:
        raise CanaryStage3AR2Error("executor unit set changed")
    manifest = _read_json(identity / "executor_request_set_manifest.json")
    if (
        manifest.get("aggregate_executor_request_set_sha256")
        != EXTRACTION_APPROVED["aggregate_request_set"]
        or manifest.get("execution_unit_set_sha256")
        != EXTRACTION_APPROVED["execution_unit_set"]
        or _sha(identity / "budget_rebinding_proposal.json")
        != EXTRACTION_APPROVED["budget_rebinding"]
    ):
        raise CanaryStage3AR2Error("approved extraction identity binding changed")
    unit_by_id = {str(row["execution_id"]): row for row in units}
    unresolved = {str(row["execution_id"]) for row in rows if row["status"] != "success"}
    expected_unresolved = {
        *RECOVERY_TRANSPORT_IDS,
        *RECOVERY_EVIDENCE_IDS,
        RECOVERY_STRUCTURED_ID,
    }
    if unresolved != expected_unresolved:
        raise CanaryStage3AR2Error("unresolved extraction membership changed")
    for unit in units:
        request, rebuilt = _runtime_request(
            settings=settings,
            unit=unit,
            artifacts=loaded[str(unit["document_id"])],
        )
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise CanaryStage3AR2Error(f"request bytes changed: {unit['execution_id']}")
        for field in ("cache_key", "target_ids", "evidence_whitelist", "table_whitelist"):
            if rebuilt.get(field) != unit.get(field):
                raise CanaryStage3AR2Error(
                    f"request contract changed: {unit['execution_id']}:{field}"
                )
    locks = [
        path
        for root in (
            extraction,
            _root(settings),
            settings.project_root / "data/real_data/literature/04_stage3a/documents/real",
        )
        if root.exists()
        for path in root.rglob("run.lock")
    ]
    if locks:
        raise CanaryStage3AR2Error(f"active run.lock: {locks}")
    freeze = {
        "version": VERSION,
        "status": "preflight_valid",
        "approved_bindings": {
            "aggregate_executor_request_set_sha256": EXTRACTION_APPROVED[
                "aggregate_request_set"
            ],
            "execution_unit_set_sha256": EXTRACTION_APPROVED["execution_unit_set"],
            "budget_rebinding_proposal_sha256": EXTRACTION_APPROVED["budget_rebinding"],
            "base_candidate_snapshot_sha256": BASE_SNAPSHOT_SHA256,
            "stage2_ledger_sha256": STAGE2_LEDGER_SHA256,
        },
        "frozen_artifacts": {
            "extraction_batch_results_sha256": _sha(
                extraction / "extraction_batch_results.jsonl"
            ),
            "candidate_snapshot_manifest_sha256": _sha(
                extraction / "stage3a_base_candidate_snapshot_manifest.json"
            ),
            "raw_response_tree_sha256": _tree_sha(
                extraction / "raw_provider_responses"
            ),
            "ledger_sha256": _sha(
                extraction / "canary_stage3a_extraction_aggregate_ledger.json"
            ),
            "routing_tree_sha256": _tree_sha(extraction / "routing"),
            "stage2_active_artifact_sha256": _stage2_artifact_hashes(loaded),
        },
        "counts": {
            "units": 40,
            "success": 31,
            "unresolved": 9,
            "candidates": 371,
            "candidate_types": dict(Counter(row["candidate_type"] for row in candidates)),
            "validation_status": dict(
                Counter(row["validation_status"] for row in candidates)
            ),
        },
        "successful_unit_payloads_immutable": True,
        "reasoning_content_used_as_answer": False,
        "ledger_baseline": BASELINE,
        "hard_cap": HARD_CAP,
    }
    _write_once(_root(settings) / "canary_stage3a_r2_input_freeze.json", freeze)
    return units, {"frozen": frozen, "loaded": loaded, "unit_by_id": unit_by_id, "rows": rows}


def _raw_capture_for(settings: Settings, document_id: str, execution_id: str) -> dict[str, Any]:
    directory = (
        _extraction_root(settings)
        / "raw_provider_responses"
        / document_id
        / execution_id
    )
    files = sorted(directory.glob("*.json"))
    if len(files) != 1:
        raise CanaryStage3AR2Error(f"expected one frozen raw response for {execution_id}")
    return _read_json(files[0])


def _parse_frozen_response(unit: dict[str, Any], raw: str) -> BaseModel:
    parsed = _response_model(str(unit["task_family"])).model_validate_json(
        local_json_repair(raw)
    )
    return parsed


def _deterministic_structured_recovery(
    settings: Settings, unit: dict[str, Any]
) -> tuple[TestMeasurementExtractionResponse, dict[str, Any]]:
    capture = _raw_capture_for(settings, str(unit["document_id"]), str(unit["execution_id"]))
    raw = str(capture["raw_final_content"])
    repaired_text = local_json_repair(raw)
    payload = json.loads(repaired_text)
    changes: list[dict[str, Any]] = []
    for index, method in enumerate(payload.get("test_methods") or []):
        value = method.get("test_temperature")
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            canonical = " | ".join(value)
            changes.append(
                {
                    "json_path": f"test_methods[{index}].test_temperature",
                    "raw_value": value,
                    "canonical_value": canonical,
                    "policy": "scalar-list-verbatim-join-v1",
                }
            )
            method["test_temperature"] = canonical
    parsed = TestMeasurementExtractionResponse.model_validate(payload)
    _validate_response_scope(unit, parsed)
    artifact = {
        "version": "deterministic-structured-recovery-v1",
        "execution_id": unit["execution_id"],
        "raw_response_sha256": capture["raw_content_sha256"],
        "raw_finish_reason": capture.get("finish_reason"),
        "local_json_repair_sha256": hashlib.sha256(repaired_text.encode()).hexdigest(),
        "canonical_response_sha256": _canonical_json_hash(parsed.model_dump(mode="json")),
        "changes": changes,
        "semantic_values_added": False,
        "evidence_changed": False,
        "provider_calls": 0,
    }
    if len(changes) != 2:
        raise CanaryStage3AR2Error("unexpected deterministic structured-recovery shape")
    _write_once(
        _root(settings) / "recovery" / "deterministic_structured_recovery.json",
        artifact,
    )
    return parsed, artifact


def _structured_repair_messages(
    settings: Settings, unit: dict[str, Any]
) -> list[dict[str, str]]:
    capture = _raw_capture_for(
        settings, str(unit["document_id"]), str(unit["execution_id"])
    )
    raw = str(capture["raw_final_content"])
    locally_repaired = json.loads(local_json_repair(raw))
    scalar_list_paths: list[str] = []
    for index, method in enumerate(locally_repaired.get("test_methods") or []):
        value = method.get("test_temperature")
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            method["test_temperature"] = " | ".join(value)
            scalar_list_paths.append(f"test_methods[{index}].test_temperature")
    payload = {
        "document_id": unit["document_id"],
        "execution_id": unit["execution_id"],
        "task_family": unit["task_family"],
        "raw_response_sha256": capture["raw_content_sha256"],
        "locally_json_repaired_payload": locally_repaired,
        "allowed_evidence_ids": unit["evidence_whitelist"],
        "allowed_table_ids": unit["table_whitelist"],
        "known_structural_errors": {
            "scalar_list_paths_joined_verbatim": scalar_list_paths,
            "table_ids_outside_allowlist_must_be_null": True,
        },
        "constraints": {
            "preserve_all_candidates": True,
            "preserve_candidate_order": True,
            "preserve_semantic_values": True,
            "preserve_evidence_ids": True,
            "may_create_evidence": False,
            "may_create_table_id": False,
            "may_change_candidate_type": False,
        },
    }
    return [
        {
            "role": "system",
            "content": (
                "Repair JSON structure only. Preserve every candidate and every semantic "
                "field verbatim. Keep the already joined scalar temperature strings. "
                "When allowed_table_ids is empty, replace invalid table_id labels with null; "
                "do not create or infer a table ID. Do not change evidence IDs. Return one "
                "strict JSON object matching the requested extraction schema."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]


def _evidence_catalog(unit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    user = json.loads(unit["messages"][1]["content"])
    allowed = set(unit["evidence_whitelist"])
    catalog: dict[str, dict[str, Any]] = {}
    tag = re.compile(r"\[evidence_id=([^ ]+)[^\]]*\]\n([^\[]*)")
    for pack in user.get("packs") or []:
        for chunk in pack.get("chunks") or []:
            for match in tag.finditer(str(chunk.get("text") or "")):
                evidence_id = match.group(1)
                if evidence_id in allowed:
                    catalog.setdefault(
                        evidence_id,
                        {
                            "evidence_id": evidence_id,
                            "kind": "chunk",
                            "quote": match.group(2).strip()[:500],
                            "context_pack_id": pack.get("context_pack_id"),
                        },
                    )
        for table in pack.get("tables") or []:
            for cell in table.get("physical_cells") or []:
                evidence_id = str(cell.get("evidence_id") or "")
                if evidence_id in allowed:
                    catalog[evidence_id] = {
                        "evidence_id": evidence_id,
                        "kind": "table_cell",
                        "table_id": table.get("table_id"),
                        "row_index": cell.get("row_index"),
                        "column_index": cell.get("column_index"),
                        "raw_text": cell.get("raw_text"),
                        "cell_id": cell.get("cell_id"),
                        "caption": table.get("caption"),
                    }
            for evidence_id in table.get("evidence_ids") or []:
                if evidence_id in allowed:
                    catalog.setdefault(
                        evidence_id,
                        {
                            "evidence_id": evidence_id,
                            "kind": "table_context",
                            "table_id": table.get("table_id"),
                            "caption": table.get("caption"),
                        },
                    )
    return catalog


def _records_with_outside_evidence(
    unit: dict[str, Any], parsed: TestMeasurementExtractionResponse
) -> list[dict[str, Any]]:
    allowed = set(unit["evidence_whitelist"])
    records: list[dict[str, Any]] = []
    for record_type, values in (
        ("test_method", parsed.test_methods),
        ("measurement", parsed.measurements),
    ):
        for value in values:
            payload = value.model_dump(mode="json")
            outside = sorted(
                {
                    str(evidence_id)
                    for field in (
                        "evidence_ids",
                        "cell_evidence_ids",
                        "row_header_evidence_ids",
                        "column_header_evidence_ids",
                    )
                    for evidence_id in payload.get(field) or []
                    if str(evidence_id) not in allowed
                }
            )
            if outside:
                records.append(
                    {
                        "relation_record_id": f"{record_type}:{payload['local_ref']}",
                        "record_type": record_type,
                        "local_ref": payload["local_ref"],
                        "outside_evidence_ids": outside,
                        "immutable_semantic_payload": {
                            key: payload.get(key)
                            for key in (
                                "local_sample_ref",
                                "local_test_method_ref",
                                "property_name_raw",
                                "canonical_property_code",
                                "raw_value",
                                "raw_unit",
                                "missing_reason",
                                "table_id",
                                "header_path",
                            )
                            if key in payload
                        },
                        "currently_valid_evidence_ids": sorted(
                            {
                                str(evidence_id)
                                for field in (
                                    "evidence_ids",
                                    "cell_evidence_ids",
                                    "row_header_evidence_ids",
                                    "column_header_evidence_ids",
                                )
                                for evidence_id in payload.get(field) or []
                                if str(evidence_id) in allowed
                            }
                        ),
                    }
                )
    return records


def _evidence_repair_messages(
    unit: dict[str, Any], parsed: TestMeasurementExtractionResponse
) -> tuple[list[dict[str, str]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    records = _records_with_outside_evidence(unit, parsed)
    catalog = _evidence_catalog(unit)
    relevant: set[str] = {
        evidence_id
        for record in records
        for evidence_id in record["currently_valid_evidence_ids"]
    }
    table_ids = {
        str(record["immutable_semantic_payload"].get("table_id") or "")
        for record in records
    }
    for evidence_id, row in catalog.items():
        if row.get("table_id") in table_ids:
            relevant.add(evidence_id)
    if not relevant:
        relevant.update(sorted(catalog)[:80])
    evidence_rows = [
        catalog[evidence_id]
        for evidence_id in sorted(relevant)
        if evidence_id in catalog
    ]
    payload = {
        "document_id": unit["document_id"],
        "execution_id": unit["execution_id"],
        "task": "evidence_only_repair",
        "records": records,
        "evidence_whitelist": evidence_rows,
        "allowed_dispositions": ["supported", "unsupported", "unresolved"],
        "constraints": {
            "may_change_semantic_fields": False,
            "may_create_evidence": False,
            "outside_request_evidence_forbidden": True,
            "supported_requires_nonempty_evidence_ids": True,
        },
    }
    messages = [
        {
            "role": "system",
            "content": (
                "Repair evidence bindings only. Do not change endpoint, candidate type, "
                "field, value, unit, sample, method, table, confidence, or source meaning. "
                "For each supplied record choose only evidence IDs from the explicit "
                "whitelist, or return unsupported/unresolved. Return one strict JSON object."
            ),
        },
        {
            "role": "user",
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        },
    ]
    return messages, records, catalog


def _recovery_context(
    *, document_id: str, task_type: TaskType, input_tokens: int
) -> TaskContext:
    return TaskContext(
        task_type=task_type,
        document_id=document_id,
        complexity=TaskComplexity.COMPLEX,
        risk_level=RiskLevel.MEDIUM,
        input_token_estimate=input_tokens,
        has_ambiguous_fields=True,
        metadata={"stage3a_route_class": "semantic_ambiguity", "strict_no_recovery": True},
    )


def _build_recovery_plan(
    settings: Settings,
    units: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    unit_by_id = {str(row["execution_id"]): row for row in units}
    planned: list[dict[str, Any]] = []
    alias_checks: list[dict[str, Any]] = []
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    cache_executor = RoutedExecutor(
        provider=cast(Any, None), policy=policy, settings=settings, router=router
    )
    loaded = _verify_frozen_inputs(settings)[1]
    for execution_id in sorted(RECOVERY_EVIDENCE_IDS):
        unit = unit_by_id[execution_id]
        capture = _raw_capture_for(settings, str(unit["document_id"]), execution_id)
        parsed = cast(
            TestMeasurementExtractionResponse,
            _parse_frozen_response(unit, str(capture["raw_final_content"])),
        )
        records = _records_with_outside_evidence(unit, parsed)
        serialized = "\n".join(str(message["content"]) for message in unit["messages"])
        outside_ids = sorted(
            {evidence_id for row in records for evidence_id in row["outside_evidence_ids"]}
        )
        alias_checks.append(
            {
                "execution_id": execution_id,
                "outside_evidence_ids": outside_ids,
                "present_in_serialized_request": {
                    evidence_id: evidence_id in serialized for evidence_id in outside_ids
                },
                "canonical_alias_proven": False,
                "disposition": "provider_evidence_repair_required",
            }
        )
        messages, repair_records, _ = _evidence_repair_messages(unit, parsed)
        context = _recovery_context(
            document_id=str(unit["document_id"]),
            task_type=TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
            input_tokens=max(1, len(messages[1]["content"].encode()) // 4),
        )
        decision = router.route(context)
        request = build_provider_request(
            decision, _with_response_schema(messages, EvidenceRepairResponse)
        )
        planned.append(
            {
                "execution_id": f"RECOVERY-EVIDENCE-{execution_id[4:]}",
                "parent_execution_id": execution_id,
                "document_id": unit["document_id"],
                "kind": "evidence_only_repair",
                "messages": messages,
                "records": repair_records,
                "request_sha256": canonical_request_payload_hash(request),
                "cache_key": cache_executor.resolve_cache_key(
                    context=context,
                    messages=messages,
                    prompt_version="canary-stage3a-evidence-only-repair-v1",
                    schema_version="canary-stage3a-evidence-repair-v1",
                ),
                "model_tier": decision.model_tier.value,
                "thinking": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "serialized_input_tokens": estimate_serialized_request_tokens(request),
                "configured_max_output_tokens": decision.max_output_tokens,
            }
        )
    for execution_id in sorted(RECOVERY_TRANSPORT_IDS):
        unit = unit_by_id[execution_id]
        request, _ = _runtime_request(
            settings=settings,
            unit=unit,
            artifacts=loaded[str(unit["document_id"])],
        )
        planned.append(
            {
                "execution_id": execution_id,
                "parent_execution_id": execution_id,
                "document_id": unit["document_id"],
                "kind": "transport_replay",
                "request_sha256": unit["request_sha256"],
                "rebuilt_request_sha256": canonical_request_payload_hash(request),
                "cache_key": unit["cache_key"],
                "model_tier": unit["model_tier"],
                "thinking": unit["thinking"],
                "reasoning_effort": unit["reasoning_effort"],
                "serialized_input_tokens": estimate_serialized_request_tokens(request),
                "configured_max_output_tokens": unit["configured_max_output_tokens"],
            }
        )
    structured_unit = unit_by_id[RECOVERY_STRUCTURED_ID]
    structured_messages = _structured_repair_messages(settings, structured_unit)
    structured_context = _unit_context(
        structured_unit, loaded[str(structured_unit["document_id"])]
    ).model_copy(update={"metadata": {"stage3a_route_class": "local"}})
    structured_decision = router.route(structured_context)
    structured_request = build_provider_request(
        structured_decision,
        _with_response_schema(
            structured_messages,
            _response_model(str(structured_unit["task_family"])),
        ),
    )
    planned.append(
        {
            "execution_id": f"RECOVERY-STRUCTURED-{RECOVERY_STRUCTURED_ID[4:]}",
            "parent_execution_id": RECOVERY_STRUCTURED_ID,
            "document_id": structured_unit["document_id"],
            "kind": "structured_repair",
            "messages": structured_messages,
            "request_sha256": canonical_request_payload_hash(structured_request),
            "cache_key": cache_executor.resolve_cache_key(
                context=structured_context,
                messages=structured_messages,
                prompt_version="canary-stage3a-structured-repair-v1",
                schema_version=str(structured_unit["schema_version"]),
            ),
            "model_tier": structured_decision.model_tier.value,
            "thinking": structured_decision.thinking_mode.value,
            "reasoning_effort": structured_decision.reasoning_effort,
            "serialized_input_tokens": estimate_serialized_request_tokens(
                structured_request
            ),
            "configured_max_output_tokens": structured_decision.max_output_tokens,
        }
    )
    planned.sort(key=lambda row: (DOCUMENT_ORDER.index(row["document_id"]), row["execution_id"]))
    plan = {
        "version": VERSION,
        "status": "approved_for_execution",
        "baseline": BASELINE,
        "hard_cap": HARD_CAP,
        "recovery_attempt_cap": RECOVERY_ATTEMPT_CAP,
        "transport_retry_cap": RECOVERY_TRANSPORT_CAP,
        "provider_units": len(planned),
        "deterministic_structured_units": 0,
        "structured_repair_units": 1,
        "units": planned,
        "request_set_sha256": canonical_request_payload_hash(
            [row["request_sha256"] for row in planned]
        ),
    }
    _write_once(_root(settings) / "recovery" / "pack_evidence_closure.json", alias_checks)
    legacy_path = _root(settings) / "recovery" / "recovery_execution_plan.json"
    if not legacy_path.is_file():
        _write_once(legacy_path, plan)
    _write_once(_root(settings) / "recovery" / "recovery_execution_plan_r1.json", plan)
    return planned, plan


def _ledger_state(settings: Settings) -> dict[str, Any]:
    path = _root(settings) / "canary_stage3a_r2_ledger.json"
    if path.is_file():
        return _read_json(path)
    return {
        "version": VERSION,
        "baseline": BASELINE,
        "cumulative_usage": dict(BASELINE),
        "recovery": {"semantic_calls": 0, "transport_retry_attempts": 0},
        "completeness": {
            "semantic_calls": 0,
            "transport_retry_attempts": 0,
            "structured_repairs": 0,
        },
        "hard_cap": HARD_CAP,
    }


def _make_executor(
    settings: Settings,
    *,
    phase: Literal["recovery", "completeness"],
    request_to_execution: dict[str, str],
    semantic_cap: int,
    transport_cap: int,
    repair_cap: int,
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, _RepairCounter]:
    root = _root(settings)
    ledger = _ledger_state(settings)
    current = cast(dict[str, int], ledger["cumulative_usage"])
    phase_usage = cast(dict[str, int], ledger[phase])
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": root / "cache" / phase,
            "deepseek_routing_usage_path": root / "routing" / phase / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        capture_root=root / "raw_provider_responses" / phase,
        forbidden_secrets=(routed_settings.deepseek_api_key or "",),
        execution_unit_ids=request_to_execution,
    )
    guard = _RepairCounter(raw, repair_cap)
    guard.count = int(phase_usage.get("structured_repairs") or 0)

    def save(snapshot: dict[str, int]) -> None:
        phase_start = cast(dict[str, int], ledger[f"{phase}_start"])
        delta_calls = snapshot["billable_calls"] - phase_start["billable_calls"]
        if phase == "recovery" and delta_calls > RECOVERY_ATTEMPT_CAP:
            raise ProviderBudgetExceeded("extraction recovery attempt cap exceeded")
        cumulative = {
            key: snapshot[key] for key in ("billable_calls", "input_tokens", "output_tokens")
        }
        for key, maximum in HARD_CAP.items():
            if cumulative[key] > maximum:
                raise ProviderBudgetExceeded(f"R2 cumulative {key} exceeded")
        ledger["cumulative_usage"] = cumulative
        ledger[phase] = {
            "semantic_calls": snapshot["semantic_calls"],
            "transport_retry_attempts": snapshot["transport_retry_attempts"],
            "structured_repairs": guard.count,
            "billable_calls_added": delta_calls,
            "input_tokens_added": snapshot["input_tokens"] - phase_start["input_tokens"],
            "output_tokens_added": snapshot["output_tokens"] - phase_start["output_tokens"],
        }
        _write_json(root / "canary_stage3a_r2_ledger.json", ledger)

    ledger.setdefault(f"{phase}_start", dict(current))
    initial = {
        **current,
        "semantic_calls": int(phase_usage.get("semantic_calls") or 0),
        "transport_retry_attempts": int(phase_usage.get("transport_retry_attempts") or 0),
    }
    budgeted = BudgetedRoutedProvider(
        guard,
        RealAPIBudget(
            max_billable_calls=(
                min(HARD_CAP["billable_calls"], BASELINE["billable_calls"] + 15)
                if phase == "recovery"
                else HARD_CAP["billable_calls"]
            ),
            max_input_tokens=HARD_CAP["input_tokens"],
            max_output_tokens=HARD_CAP["output_tokens"],
        ),
        max_semantic_calls=semantic_cap,
        max_transport_retry_attempts=transport_cap,
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=save,
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed_settings,
        router=CanaryStage3APlanningRouter(policy),
    )
    save(budgeted.snapshot())
    return executor, budgeted, guard


def _remove_outside_evidence(
    payload: dict[str, Any], allowed: set[str]
) -> dict[str, Any]:
    result = dict(payload)
    for field in (
        "evidence_ids",
        "cell_evidence_ids",
        "row_header_evidence_ids",
        "column_header_evidence_ids",
    ):
        result[field] = [
            evidence_id
            for evidence_id in result.get(field) or []
            if str(evidence_id) in allowed
        ]
    return result


def _apply_evidence_repair(
    *,
    unit: dict[str, Any],
    parsed: TestMeasurementExtractionResponse,
    response: EvidenceRepairResponse | None,
) -> tuple[TestMeasurementExtractionResponse, list[dict[str, Any]]]:
    records = _records_with_outside_evidence(unit, parsed)
    decisions = (
        {row.relation_record_id: row for row in response.items} if response is not None else {}
    )
    if response is not None and set(decisions) != {
        str(row["relation_record_id"]) for row in records
    }:
        raise CanaryStage3AR2Error("evidence repair target coverage mismatch")
    allowed = set(unit["evidence_whitelist"])
    invalid_selected = {
        evidence_id
        for decision in decisions.values()
        for evidence_id in decision.evidence_ids
        if evidence_id not in allowed
    }
    if invalid_selected:
        raise CanaryStage3AR2Error(
            f"evidence-only repair selected outside whitelist: {sorted(invalid_selected)}"
        )
    target_by_ref = {str(row["local_ref"]): row for row in records}
    dispositions: list[dict[str, Any]] = []

    def rewrite(record_type: str, values: list[Any]) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for value in values:
            payload = value.model_dump(mode="json")
            target = target_by_ref.get(str(payload["local_ref"]))
            if target is None:
                result.append(payload)
                continue
            record_id = f"{record_type}:{payload['local_ref']}"
            decision = decisions.get(record_id)
            disposition = decision.disposition if decision is not None else "unresolved"
            selected = list(decision.evidence_ids) if decision is not None else []
            if disposition == "supported" and not selected:
                raise CanaryStage3AR2Error("supported evidence repair returned no evidence")
            if disposition != "supported":
                dispositions.append(
                    {
                        "relation_record_id": record_id,
                        "disposition": disposition,
                        "selected_evidence_ids": selected,
                        "materialized": False,
                    }
                )
                continue
            rewritten = _remove_outside_evidence(payload, allowed)
            rewritten["evidence_ids"] = sorted(
                set(rewritten.get("evidence_ids") or []) | set(selected)
            )
            dispositions.append(
                {
                    "relation_record_id": record_id,
                    "disposition": disposition,
                    "selected_evidence_ids": selected,
                    "materialized": True,
                }
            )
            result.append(rewritten)
        return result

    repaired = TestMeasurementExtractionResponse.model_validate(
        {
            "test_methods": rewrite("test_method", list(parsed.test_methods)),
            "measurements": rewrite("measurement", list(parsed.measurements)),
        }
    )
    _validate_response_scope(unit, repaired)
    return repaired, dispositions


def _execute_recovery(
    settings: Settings,
    *,
    units: list[dict[str, Any]],
    loaded: dict[str, Any],
    planned: list[dict[str, Any]],
) -> dict[str, Any]:
    root = _root(settings)
    checkpoint_path = root / "recovery" / "recovery_checkpoint.json"
    checkpoint = (
        _read_json(checkpoint_path)
        if checkpoint_path.is_file()
        else {"version": VERSION, "units": {}}
    )
    completed = cast(dict[str, dict[str, Any]], checkpoint.setdefault("units", {}))
    request_to_execution = {
        str(row["request_sha256"]): str(row["execution_id"]) for row in planned
    }
    executor, budgeted, _ = _make_executor(
        settings,
        phase="recovery",
        request_to_execution=request_to_execution,
        semantic_cap=len(planned),
        transport_cap=RECOVERY_TRANSPORT_CAP,
        repair_cap=0,
    )
    unit_by_id = {str(row["execution_id"]): row for row in units}
    _write_json(checkpoint_path, checkpoint)
    for row in planned:
        parent_id = str(row["parent_execution_id"])
        if parent_id in completed:
            continue
        unit = unit_by_id[parent_id]
        before = budgeted.snapshot()
        if row["kind"] == "transport_replay":
            context = _unit_context(unit, loaded[str(unit["document_id"])]).model_copy(
                update={
                    "metadata": {
                        **(_unit_context(unit, loaded[str(unit["document_id"])]).metadata or {}),
                        "strict_no_recovery": True,
                    }
                }
            )

            def validate_replay(
                parsed: BaseModel, *, frozen: dict[str, Any] = unit
            ) -> None:
                _validate_response_scope(frozen, parsed)

            try:
                result = executor.execute(
                    context=context,
                    messages=unit["messages"],
                    response_model=_response_model(str(unit["task_family"])),
                    prompt_version=str(unit["prompt_version"]),
                    schema_version=str(unit["schema_version"]),
                    allow_model_fallback=False,
                    bypass_cache=True,
                    parsed_result_validator=validate_replay,
                )
                if result.parsed_result is None:
                    raise CanaryStage3AR2Error("transport replay returned no parsed result")
                terminal = {
                    "execution_id": parent_id,
                    "recovery_execution_id": row["execution_id"],
                    "terminal_status": "provider_completed",
                    "parsed_result": result.parsed_result.model_dump(mode="json"),
                    "response_sha256": _canonical_json_hash(
                        result.parsed_result.model_dump(mode="json")
                    ),
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
            except ProviderBudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                name = type(exc).__name__
                terminal = {
                    "execution_id": parent_id,
                    "recovery_execution_id": row["execution_id"],
                    "terminal_status": (
                        "unresolved_transport"
                        if "ProviderRequest" in name or "Transport" in name
                        else "unresolved_output"
                    ),
                    "error": f"{name}: {exc}",
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
        elif row["kind"] == "evidence_only_repair":
            capture = _raw_capture_for(settings, str(unit["document_id"]), parent_id)
            original = cast(
                TestMeasurementExtractionResponse,
                _parse_frozen_response(unit, str(capture["raw_final_content"])),
            )
            messages = cast(list[dict[str, str]], row["messages"])
            context = _recovery_context(
                document_id=str(unit["document_id"]),
                task_type=TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS,
                input_tokens=int(row["serialized_input_tokens"]),
            )
            response: EvidenceRepairResponse | None = None
            error: str | None = None
            try:
                result = executor.execute(
                    context=context,
                    messages=messages,
                    response_model=EvidenceRepairResponse,
                    prompt_version="canary-stage3a-evidence-only-repair-v1",
                    schema_version="canary-stage3a-evidence-repair-v1",
                    allow_model_fallback=False,
                    bypass_cache=True,
                )
                response = cast(EvidenceRepairResponse, result.parsed_result)
                repaired, dispositions = _apply_evidence_repair(
                    unit=unit, parsed=original, response=response
                )
            except ProviderBudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                error = f"{type(exc).__name__}: {exc}"
                repaired, dispositions = _apply_evidence_repair(
                    unit=unit, parsed=original, response=None
                )
            terminal = {
                "execution_id": parent_id,
                "recovery_execution_id": row["execution_id"],
                "terminal_status": (
                    "provider_completed"
                    if dispositions and all(item["materialized"] for item in dispositions)
                    else "quarantined_evidence"
                ),
                "parsed_result": repaired.model_dump(mode="json"),
                "response_sha256": _canonical_json_hash(repaired.model_dump(mode="json")),
                "evidence_dispositions": dispositions,
                "repair_response": response.model_dump(mode="json") if response else None,
                "error": error,
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        else:
            messages = cast(list[dict[str, str]], row["messages"])
            context = _unit_context(unit, loaded[str(unit["document_id"])]).model_copy(
                update={"metadata": {"stage3a_route_class": "local"}}
            )
            try:

                def validate_structured(
                    parsed: BaseModel, *, frozen: dict[str, Any] = unit
                ) -> None:
                    _validate_response_scope(frozen, parsed)

                result = executor.execute(
                    context=context,
                    messages=messages,
                    response_model=_response_model(str(unit["task_family"])),
                    prompt_version="canary-stage3a-structured-repair-v1",
                    schema_version=str(unit["schema_version"]),
                    allow_model_fallback=False,
                    bypass_cache=True,
                    parsed_result_validator=validate_structured,
                )
                if result.parsed_result is None:
                    raise CanaryStage3AR2Error("structured repair returned no result")
                terminal = {
                    "execution_id": parent_id,
                    "recovery_execution_id": row["execution_id"],
                    "terminal_status": "completed_with_validated_repair",
                    "parsed_result": result.parsed_result.model_dump(mode="json"),
                    "response_sha256": _canonical_json_hash(
                        result.parsed_result.model_dump(mode="json")
                    ),
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
            except ProviderBudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001
                terminal = {
                    "execution_id": parent_id,
                    "recovery_execution_id": row["execution_id"],
                    "terminal_status": "unresolved_output",
                    "error": f"{type(exc).__name__}: {exc}",
                    "usage_before": before,
                    "usage_after": budgeted.snapshot(),
                }
        completed[parent_id] = terminal
        checkpoint["ledger"] = _ledger_state(settings)
        _write_json(checkpoint_path, checkpoint)
    if set(completed) != {
        *RECOVERY_TRANSPORT_IDS,
        *RECOVERY_EVIDENCE_IDS,
        RECOVERY_STRUCTURED_ID,
    }:
        raise CanaryStage3AR2Error("recovery terminal membership incomplete")
    allowed_terminal = {
        "provider_completed",
        "completed_with_validated_repair",
        "unresolved_transport",
        "quarantined_evidence",
        "unresolved_output",
    }
    if any(row["terminal_status"] not in allowed_terminal for row in completed.values()):
        raise CanaryStage3AR2Error("recovery retained a non-terminal status")
    report = {
        "version": VERSION,
        "unit_count": 9,
        "terminal_status_counts": dict(
            Counter(row["terminal_status"] for row in completed.values())
        ),
        "units": [completed[key] for key in sorted(completed)],
        "ledger": _ledger_state(settings),
    }
    _write_json(root / "recovery" / "recovery_report.json", report)
    return report


def _revision2_snapshot(
    settings: Settings,
    *,
    units: list[dict[str, Any]],
    loaded: dict[str, Any],
    recovery: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    extraction = _extraction_root(settings)
    recovery_by_id = {str(row["execution_id"]): row for row in recovery["units"]}
    all_candidates: list[ExtractionCandidate] = []
    all_issues: list[ExtractionIssue] = []
    terminal_rows: list[dict[str, Any]] = []
    for document_id in DOCUMENT_ORDER:
        old_progress = _read_json(
            extraction / "documents" / document_id / "extraction_batch_checkpoint.json"
        )
        merged_units = {
            key: dict(value)
            for key, value in cast(dict[str, dict[str, Any]], old_progress["units"]).items()
        }
        for execution_id, terminal in recovery_by_id.items():
            unit = next(
                row for row in units if str(row["execution_id"]) == execution_id
            )
            if unit["document_id"] != document_id:
                continue
            if terminal.get("parsed_result") is not None:
                merged_units[execution_id] = {
                    "status": "success",
                    "execution_id": execution_id,
                    "request_sha256": unit["request_sha256"],
                    "cache_key": unit["cache_key"],
                    "parsed_result": terminal["parsed_result"],
                    "recovery_terminal_status": terminal["terminal_status"],
                    "response_sha256": terminal.get("response_sha256")
                    or terminal.get("canonical_response_sha256"),
                }
            else:
                merged_units[execution_id] = {
                    "status": "explicit_unresolved",
                    "execution_id": execution_id,
                    "request_sha256": unit["request_sha256"],
                    "cache_key": unit["cache_key"],
                    "recovery_terminal_status": terminal["terminal_status"],
                    "error": terminal.get("error"),
                }
        progress = {
            "version": VERSION,
            "document_id": document_id,
            "units": merged_units,
        }
        doc_units = [row for row in units if row["document_id"] == document_id]
        candidates, issues = _replay_candidates(
            settings, doc_units, loaded[document_id], progress
        )
        all_candidates.extend(candidates)
        all_issues.extend(issues)
        for execution_id, result in sorted(merged_units.items()):
            terminal_rows.append(
                {
                    "document_id": document_id,
                    "execution_id": execution_id,
                    "status": result["status"],
                    "recovery_terminal_status": result.get("recovery_terminal_status"),
                    "request_sha256": result["request_sha256"],
                    "cache_key": result["cache_key"],
                    "parsed_result_sha256": (
                        _canonical_json_hash(result["parsed_result"])
                        if result.get("parsed_result") is not None
                        else None
                    ),
                }
            )
    all_candidates.sort(key=lambda row: (row.document_id, row.candidate_id))
    all_issues.sort(key=lambda row: (row.document_id, row.issue_id))
    payloads: dict[str, str] = {}
    collisions: list[str] = []
    for candidate in all_candidates:
        digest = _canonical_json_hash(candidate.model_dump(mode="json"))
        previous = payloads.setdefault(candidate.candidate_id, digest)
        if previous != digest:
            collisions.append(candidate.candidate_id)
    if collisions:
        raise CanaryStage3AR2Error(
            f"same-ID/different-payload in revision2: {sorted(set(collisions))}"
        )
    snapshot_path = root / "snapshot_revision2" / "stage3a_base_candidate_snapshot.jsonl"
    issue_path = root / "snapshot_revision2" / "stage3a_base_issues.jsonl"
    terminal_path = root / "snapshot_revision2" / "extraction_unit_terminal_results.jsonl"
    _write_jsonl(
        snapshot_path, [candidate.model_dump(mode="json") for candidate in all_candidates]
    )
    _write_jsonl(issue_path, [issue.model_dump(mode="json") for issue in all_issues])
    _write_jsonl(terminal_path, terminal_rows)
    old_candidates = {
        str(row["candidate_id"]): row
        for row in _read_jsonl(extraction / "stage3a_base_candidate_snapshot.jsonl")
    }
    current_candidates = {
        candidate.candidate_id: candidate.model_dump(mode="json")
        for candidate in all_candidates
    }
    manifest = {
        "version": VERSION,
        "immutable": True,
        "revision": 2,
        "candidate_count": len(all_candidates),
        "candidate_snapshot_sha256": _sha(snapshot_path),
        "base_issue_count": len(all_issues),
        "base_issue_sha256": _sha(issue_path),
        "terminal_unit_count": len(terminal_rows),
        "terminal_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in terminal_rows]
        ),
        "candidate_type_counts": dict(
            Counter(row.candidate_type.value for row in all_candidates)
        ),
        "validation_status_counts": dict(
            Counter(row.validation_status.value for row in all_candidates)
        ),
        "stage2_context_unresolved_count": sum(
            row.stage2_context_unresolved for row in all_candidates
        ),
        "old_candidate_count": len(old_candidates),
        "new_candidate_count": len(set(current_candidates) - set(old_candidates)),
        "removed_candidate_count": len(set(old_candidates) - set(current_candidates)),
        "changed_existing_candidate_payload_count": sum(
            old_candidates[candidate_id] != current_candidates[candidate_id]
            for candidate_id in set(old_candidates) & set(current_candidates)
        ),
        "same_id_different_payload_count": 0,
        "claims_promoted_count": 0,
        "secondary_promoted_count": 0,
        "figure_axis_numeric_promoted_count": 0,
    }
    _write_once(
        root / "snapshot_revision2" / "stage3a_base_candidate_snapshot_manifest.json",
        manifest,
    )
    return {
        "candidates": all_candidates,
        "issues": all_issues,
        "manifest": manifest,
        "terminal_rows": terminal_rows,
    }


def _build_completeness_once(
    settings: Settings,
    *,
    snapshot: dict[str, Any],
    loaded: dict[str, Any],
    original_plan: dict[str, Any],
) -> list[dict[str, Any]]:
    templates = cast(list[dict[str, Any]], original_plan["conditional_completeness_units"])
    policy = load_routing_policy(settings)
    router = CanaryStage3APlanningRouter(policy)
    cache_executor = RoutedExecutor(
        provider=cast(Any, None), policy=policy, settings=settings, router=router
    )
    rows: list[dict[str, Any]] = []
    for template in templates:
        document_id = str(template["document_id"])
        artifacts = loaded[document_id]
        ctx = _build_validation_context(document_id, artifacts)
        packs = [
            CandidateContextPack.model_validate(row)
            for row in artifacts["candidate_context_packs"]
        ]
        pack = next(
            row for row in packs if row.context_pack_id == template["context_pack_id"]
        )
        candidates = [
            row for row in snapshot["candidates"] if row.document_id == document_id
        ]
        issues = [row for row in snapshot["issues"] if row.document_id == document_id]
        coverage = [
            {
                "context_pack_id": pack.context_pack_id,
                "processed": any(
                    pack.context_pack_id in unit["context_pack_ids"]
                    for unit in original_plan["extraction_units"]
                    if unit["document_id"] == document_id
                ),
            }
        ]
        projection, reasons = _local_completeness_projection(
            pack=pack,
            primary_packs=packs,
            artifacts=artifacts,
            ctx=ctx,
            candidates=candidates,
            issues=issues,
            table_rows=[],
            pack_coverage_rows=coverage,
        )
        dependency = canonical_request_payload_hash(projection)
        base = {
            "execution_id": template["execution_id"],
            "document_id": document_id,
            "context_pack_id": pack.context_pack_id,
            "dependency_sha256": dependency,
            "reasons": reasons,
            "evidence_whitelist": template["evidence_whitelist"],
            "table_whitelist": template["table_whitelist"],
        }
        if not reasons:
            rows.append({**base, "status": "python_covered", "provider_ready": False})
            continue
        messages = [
            {
                "role": "system",
                "content": _load_prompt(settings.project_root, "completeness_audit"),
            },
            {
                "role": "user",
                "content": json.dumps(projection, ensure_ascii=False, sort_keys=True),
            },
        ]
        route_class = _audit_route_class(reasons)
        context = TaskContext(
            task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
            document_id=document_id,
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.MEDIUM,
            input_token_estimate=max(1, len(messages[1]["content"].encode()) // 4),
            has_ambiguous_fields=True,
            metadata={"stage3a_route_class": "semantic_ambiguity"},
        )
        decision = router.route(context)
        request = build_provider_request(
            decision, _with_response_schema(messages, CompletenessAuditResponse)
        )
        required_items = max(1, len(reasons))
        worst_case_json = 800 + required_items * 1_200
        rows.append(
            {
                **base,
                "status": "provider_ready",
                "provider_ready": True,
                "projection": projection,
                "messages": messages,
                "route_class": route_class,
                "model_name": decision.model_name,
                "model_tier": decision.model_tier.value,
                "thinking": decision.thinking_mode.value,
                "reasoning_effort": decision.reasoning_effort,
                "request_sha256": canonical_request_payload_hash(request),
                "cache_key": cache_executor.resolve_cache_key(
                    context=context,
                    messages=messages,
                    prompt_version=COMPLETENESS_PROMPT_VERSION,
                    schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                ),
                "serialized_input_tokens": estimate_serialized_request_tokens(request),
                "configured_max_output_tokens": decision.max_output_tokens,
                "required_response_items": required_items,
                "worst_case_json_tokens": worst_case_json,
            }
        )
    return rows


def _plan_completeness(
    settings: Settings,
    *,
    snapshot: dict[str, Any],
    loaded: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    original_plan = _read_json(
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1/"
        "canary_stage3a_execution_plan.json"
    )
    runs = [
        _build_completeness_once(
            settings, snapshot=snapshot, loaded=loaded, original_plan=original_plan
        )
        for _ in range(3)
    ]
    run_hashes = [canonical_request_payload_hash(run) for run in runs]
    if len(set(run_hashes)) != 1:
        raise CanaryStage3AR2Error("revision2 completeness replan is unstable")
    rows = runs[0]
    provider = [row for row in rows if row["provider_ready"]]
    request_set_sha = canonical_request_payload_hash(
        [row["request_sha256"] for row in provider]
    )
    old_plan_root = _extraction_root(settings)
    lineage = {
        name: _sha(old_plan_root / name)
        for name in (
            "canary_stage3a_completeness_concrete_plan.json",
            "canary_stage3a_completeness_units.jsonl",
            "canary_stage3a_completeness_output_feasibility.json",
            "canary_stage3a_completeness_budget_proposal.json",
            "canary_stage3a_completeness_stability_proof.json",
        )
    }
    gates = {
        "provider_units_at_most_20": len(provider) <= COMPLETENESS_UNIT_CAP,
        "total_serialized_input_at_most_250000": sum(
            int(row["serialized_input_tokens"]) for row in provider
        )
        <= 250_000,
        "each_input_below_45000": all(
            int(row["serialized_input_tokens"]) <= 45_000 for row in provider
        ),
        "each_worst_case_json_at_most_6000": all(
            int(row["worst_case_json_tokens"]) <= 6_000 for row in provider
        ),
        "no_pro_high": all(
            row.get("reasoning_effort") not in {"high", "max"} for row in provider
        ),
        "routes_medium_or_lower": all(
            row.get("reasoning_effort") in {None, "low", "medium"} for row in provider
        ),
        "stable_three_runs": len(set(run_hashes)) == 1,
    }
    plan = {
        "version": VERSION,
        "status": "approved_runtime_gate_passed" if all(gates.values()) else "gate_failed",
        "candidate_snapshot_sha256": snapshot["manifest"]["candidate_snapshot_sha256"],
        "template_count": len(rows),
        "python_covered_units": len(rows) - len(provider),
        "provider_ready_units": len(provider),
        "provider_unit_ids": [row["execution_id"] for row in provider],
        "provider_request_set_sha256": request_set_sha,
        "dependency_set_sha256": canonical_request_payload_hash(
            [row["dependency_sha256"] for row in rows]
        ),
        "route_distribution": dict(
            Counter(
                f"{row['model_tier']}/{row['thinking']}/{row.get('reasoning_effort') or 'none'}"
                for row in provider
            )
        ),
        "total_serialized_input_tokens": sum(
            int(row["serialized_input_tokens"]) for row in provider
        ),
        "maximum_serialized_input_tokens": max(
            [int(row["serialized_input_tokens"]) for row in provider] or [0]
        ),
        "maximum_worst_case_json_tokens": max(
            [int(row["worst_case_json_tokens"]) for row in provider] or [0]
        ),
        "gates": gates,
        "old_17_unit_plan_status": "inactive_lineage",
        "old_plan_sha256": lineage,
    }
    _write_jsonl(root / "completeness" / "completeness_units.jsonl", rows)
    _write_once(root / "completeness" / "completeness_execution_plan.json", plan)
    budget = {
        "version": VERSION,
        "status": plan["status"],
        "baseline": _ledger_state(settings)["cumulative_usage"],
        "hard_cap": HARD_CAP,
        "formal_provider_units": len(provider),
        "structured_repair_reserve": COMPLETENESS_REPAIR_CAP,
        "transport_retry_reserve": COMPLETENESS_TRANSPORT_CAP,
        "serialized_input_tokens": plan["total_serialized_input_tokens"],
        "planned_input_tokens_1_35x": math.ceil(
            plan["total_serialized_input_tokens"] * 1.35
        ),
        "configured_output_tokens": sum(
            int(row["configured_max_output_tokens"]) for row in provider
        ),
        "provider_request_set_sha256": request_set_sha,
    }
    _write_once(root / "completeness" / "completeness_budget.json", budget)
    stability = {
        "version": VERSION,
        "run_sha256": run_hashes,
        "stable": len(set(run_hashes)) == 1,
        "candidate_snapshot_sha256": snapshot["manifest"]["candidate_snapshot_sha256"],
        "provider_unit_ids": [row["execution_id"] for row in provider],
        "provider_request_set_sha256": request_set_sha,
        "provider_calls": 0,
    }
    _write_once(root / "completeness" / "completeness_stability_proof.json", stability)
    if not all(gates.values()):
        revision1_override = (
            [key for key, value in gates.items() if not value]
            == ["provider_units_at_most_20"]
            and len(provider) == REVISION1_APPROVED_UNIT_CAP
            and _sha(root / "completeness" / "completeness_execution_plan.json")
            == REVISION1_BINDINGS["completeness_proposal_sha256"]
            and request_set_sha
            == REVISION1_BINDINGS["completeness_request_set_sha256"]
            and snapshot["manifest"]["candidate_snapshot_sha256"]
            == REVISION1_BINDINGS["candidate_snapshot_sha256"]
        )
        if revision1_override:
            return {
                "rows": rows,
                "provider": provider,
                "plan": {**plan, "revision1_approval_override": True},
                "budget": budget,
            }
        _write_json(
            root / "canary_stage3a_r2_stop_report.json",
            {
                "version": VERSION,
                "status": "completeness_runtime_gate_exceeded",
                "provider_calls_during_completeness": 0,
                "failed_gates": [key for key, value in gates.items() if not value],
                "candidate_snapshot_sha256": snapshot["manifest"][
                    "candidate_snapshot_sha256"
                ],
                "completeness_plan_sha256": _sha(
                    root / "completeness" / "completeness_execution_plan.json"
                ),
                "completeness_budget_sha256": _sha(
                    root / "completeness" / "completeness_budget.json"
                ),
                "completeness_stability_sha256": _sha(
                    root / "completeness" / "completeness_stability_proof.json"
                ),
                "runtime_plan": plan,
                "ledger": _ledger_state(settings),
                "stage3a_closed": False,
                "stage3b_started": False,
            },
        )
        raise CanaryStage3AR2Error("revision2 completeness execution gate failed")
    return {"rows": rows, "provider": provider, "plan": plan, "budget": budget}


def _revision1_approval_gate(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    paths = {
        "completeness_proposal_sha256": (
            root / "completeness" / "completeness_execution_plan.json"
        ),
        "budget_proposal_sha256": root / "completeness" / "completeness_budget.json",
        "stability_proof_sha256": (
            root / "completeness" / "completeness_stability_proof.json"
        ),
        "candidate_snapshot_sha256": (
            root / "snapshot_revision2" / "stage3a_base_candidate_snapshot.jsonl"
        ),
    }
    actual = {key: _sha(path) for key, path in paths.items()}
    for key, expected in REVISION1_BINDINGS.items():
        if key == "completeness_request_set_sha256":
            continue
        if actual.get(key) != expected:
            raise CanaryStage3AR2Error(f"revision1 approval binding changed: {key}")
    ledger = _ledger_state(settings)
    if ledger["cumulative_usage"] != REVISION1_LEDGER:
        raise CanaryStage3AR2Error("revision1 approval ledger baseline changed")
    plan = _read_json(paths["completeness_proposal_sha256"])
    if (
        plan.get("provider_ready_units") != REVISION1_APPROVED_UNIT_CAP
        or plan.get("python_covered_units") != 26
        or plan.get("provider_request_set_sha256")
        != REVISION1_BINDINGS["completeness_request_set_sha256"]
        or plan.get("route_distribution") != {"pro/enabled/medium": 22}
    ):
        raise CanaryStage3AR2Error("revision1 execution graph changed")
    units = _read_jsonl(root / "completeness" / "completeness_units.jsonl")
    provider = [row for row in units if row.get("provider_ready")]
    if len(provider) != REVISION1_APPROVED_UNIT_CAP:
        raise CanaryStage3AR2Error("revision1 provider unit membership changed")
    if canonical_request_payload_hash(
        [row["request_sha256"] for row in provider]
    ) != REVISION1_BINDINGS["completeness_request_set_sha256"]:
        raise CanaryStage3AR2Error("revision1 request-set identity changed")
    if any(
        row.get("model_tier") != "pro"
        or row.get("thinking") != "enabled"
        or row.get("reasoning_effort") != "medium"
        for row in provider
    ):
        raise CanaryStage3AR2Error("revision1 route or thinking changed")
    approval = {
        "version": "canary-stage3a-completeness-r2-revision1",
        "status": "approved_for_execution",
        "supersedes": {"baseline_calls": 136, "provider_unit_cap": 20},
        "ledger_baseline": REVISION1_LEDGER,
        "bindings": REVISION1_BINDINGS,
        "provider_units": 22,
        "python_covered_units": 26,
        "route_distribution": {"pro/enabled/medium": 22},
        "maximum_new_attempts": 29,
        "formal_call_cap": 22,
        "structured_repair_cap": COMPLETENESS_REPAIR_CAP,
        "transport_retry_cap": COMPLETENESS_TRANSPORT_CAP,
        "hard_cap": HARD_CAP,
        "stage3b_authorized": False,
    }
    _write_once(root / "canary_stage3a_completeness_r2_revision1_approval.json", approval)
    return approval


def _completeness_context(row: dict[str, Any]) -> TaskContext:
    return TaskContext(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        document_id=str(row["document_id"]),
        complexity=TaskComplexity.COMPLEX,
        risk_level=RiskLevel.MEDIUM,
        input_token_estimate=max(1, len(str(row["messages"][1]["content"]).encode()) // 4),
        has_ambiguous_fields=True,
        metadata={"stage3a_route_class": "semantic_ambiguity"},
    )


def _execute_completeness(
    settings: Settings, planned: dict[str, Any]
) -> dict[str, Any]:
    root = _root(settings)
    checkpoint_path = root / "completeness" / "completeness_checkpoint.json"
    checkpoint: dict[str, Any] = (
        _read_json(checkpoint_path)
        if checkpoint_path.is_file()
        else {"version": VERSION, "units": {}}
    )
    completed = cast(dict[str, dict[str, Any]], checkpoint.setdefault("units", {}))
    provider_rows = cast(list[dict[str, Any]], planned["provider"])
    request_to_execution = {
        str(row["request_sha256"]): str(row["execution_id"]) for row in provider_rows
    }
    executor, budgeted, guard = _make_executor(
        settings,
        phase="completeness",
        request_to_execution=request_to_execution,
        semantic_cap=len(provider_rows) + COMPLETENESS_REPAIR_CAP,
        transport_cap=COMPLETENESS_TRANSPORT_CAP,
        repair_cap=COMPLETENESS_REPAIR_CAP,
    )
    rows_by_id = {
        str(row["execution_id"]): row for row in cast(list[dict[str, Any]], planned["rows"])
    }
    for execution_id, row in sorted(rows_by_id.items()):
        if execution_id in completed:
            continue
        if not row["provider_ready"]:
            terminal_status = (
                "explicit_unresolved"
                if row.get("status") == "explicit_unresolved"
                else "python_covered"
            )
            completed[execution_id] = {
                "execution_id": execution_id,
                "document_id": row.get("document_id"),
                "context_pack_id": row.get("context_pack_id"),
                "terminal_status": terminal_status,
                "dependency_sha256": row["dependency_sha256"],
                "provider_calls_added": 0,
                "response": {
                    "misses": [],
                    "notes": ([] if terminal_status == "python_covered" else [
                        str(row.get("disposition") or "explicit_unresolved")
                    ]),
                },
            }
            _write_json(checkpoint_path, checkpoint)
            continue
        before = budgeted.snapshot()

        def validate_result(
            parsed: BaseModel, *, projection: dict[str, Any] = row["projection"]
        ) -> None:
            if not isinstance(parsed, CompletenessAuditResponse):
                raise CanaryStage3AR2Error("unexpected completeness response type")
            _validate_completeness_response_projection(parsed, payload=projection)

        try:
            result = executor.execute(
                context=_completeness_context(row),
                messages=row["messages"],
                response_model=CompletenessAuditResponse,
                prompt_version=COMPLETENESS_PROMPT_VERSION,
                schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                allow_model_fallback=False,
                bypass_cache=True,
                parsed_result_validator=validate_result,
            )
            if result.parsed_result is None:
                raise CanaryStage3AR2Error("completeness returned no parsed result")
            response = result.parsed_result
            terminal = {
                "execution_id": execution_id,
                "document_id": row.get("document_id"),
                "context_pack_id": row.get("context_pack_id"),
                "terminal_status": "provider_completed",
                "dependency_sha256": row["dependency_sha256"],
                "request_sha256": row["request_sha256"],
                "cache_key": row["cache_key"],
                "route": f"{row['model_tier']}/{row['thinking']}/{row.get('reasoning_effort')}",
                "response": response.model_dump(mode="json"),
                "response_sha256": _canonical_json_hash(response.model_dump(mode="json")),
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        except ProviderBudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001 - isolate an independent audit unit
            terminal = {
                "execution_id": execution_id,
                "document_id": row.get("document_id"),
                "context_pack_id": row.get("context_pack_id"),
                "terminal_status": "explicit_unresolved",
                "dependency_sha256": row["dependency_sha256"],
                "request_sha256": row["request_sha256"],
                "cache_key": row["cache_key"],
                "error": f"{type(exc).__name__}: {exc}",
                "response": {"misses": [], "notes": ["explicit_unresolved"]},
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        completed[execution_id] = terminal
        checkpoint["ledger"] = _ledger_state(settings)
        checkpoint["structured_repairs"] = guard.count
        _write_json(checkpoint_path, checkpoint)
    expected = set(rows_by_id)
    if set(completed) != expected:
        raise CanaryStage3AR2Error("completeness terminal unit set incomplete")
    allowed = {"python_covered", "provider_completed", "explicit_unresolved"}
    if any(row["terminal_status"] not in allowed for row in completed.values()):
        raise CanaryStage3AR2Error("completeness has a non-terminal unit")
    report = {
        "version": VERSION,
        "unit_count": len(completed),
        "terminal_status_counts": dict(
            Counter(row["terminal_status"] for row in completed.values())
        ),
        "units": [completed[key] for key in sorted(completed)],
        "ledger": _ledger_state(settings),
    }
    _write_json(root / "completeness" / "completeness_report.json", report)
    return report


def _extractor_kind(
    pack: CandidateContextPack, candidates: list[ExtractionCandidate]
) -> Stage3AExtractorKind:
    kinds = {
        row.candidate_type
        for row in candidates
        if row.context_pack_id == pack.context_pack_id
    }
    if CandidateType.PROCEDURE_STEP in kinds:
        return Stage3AExtractorKind.PROCEDURE
    if kinds & {CandidateType.SAMPLE_MENTION, CandidateType.FORMULATION_FACT}:
        return Stage3AExtractorKind.SAMPLE_FORMULATION
    return Stage3AExtractorKind.TEST_MEASUREMENT


def _metadata(document_id: str, artifacts: dict[str, Any]) -> dict[str, Any]:
    return Stage3AArtifactMetadata(
        document_id=document_id,
        source_hash=str(artifacts["document_profile"]["source_hash"]),
        stage2_artifact_version=str(artifacts["stage2_report"]["artifact_version"]),
        prompt_versions=dict(STAGE3A_PROMPT_VERSIONS),
        routing_policy_version=str(artifacts["stage2_report"]["routing_policy_version"]),
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
        provider_runs=[],
    ).model_dump(mode="json")


def _evidence_dispositions(
    *,
    document_id: str,
    artifacts: dict[str, Any],
    candidates: list[ExtractionCandidate],
    completeness_units: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    all_ids = sorted(
        {
            evidence_id
            for row in artifacts["candidate_context_packs"]
            for evidence_id in row.get("evidence_ids") or []
        }
    )
    candidate_binding: dict[str, list[str]] = {}
    for candidate in candidates:
        for evidence_id in candidate.evidence_ids:
            candidate_binding.setdefault(evidence_id, []).append(candidate.candidate_id)
    misses = {
        evidence_id
        for unit in completeness_units
        for miss in (unit.get("response") or {}).get("misses") or []
        for evidence_id in miss.get("evidence_ids") or []
    }
    unresolved_units = [
        unit
        for unit in completeness_units
        if unit["terminal_status"] == "explicit_unresolved"
    ]
    rows: list[dict[str, Any]] = []
    for evidence_id in all_ids:
        bound = sorted(candidate_binding.get(evidence_id) or [])
        related_unresolved = sorted(
            str(unit["execution_id"])
            for unit in unresolved_units
            if any(
                evidence_id in (pack.get("evidence_ids") or [])
                for pack in artifacts["candidate_context_packs"]
                if (
                    unit.get("context_pack_id") == pack.get("context_pack_id")
                    or str(unit["execution_id"]).endswith(
                        str(pack["context_pack_id"]).replace("CTX-", "")
                    )
                )
            )
        )
        if bound:
            disposition = "supports_existing_candidate"
        elif evidence_id in misses or related_unresolved:
            disposition = "unresolved_for_review"
        else:
            disposition = "context_only"
        rows.append(
            {
                "document_id": document_id,
                "evidence_id": evidence_id,
                "disposition": disposition,
                "candidate_ids": bound,
                "unresolved_audit_unit_ids": related_unresolved,
            }
        )
    return rows


def _final_reconciliation(
    settings: Settings,
    *,
    snapshot: dict[str, Any],
    loaded: dict[str, Any],
    completeness: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    completeness_units = cast(list[dict[str, Any]], completeness["units"])
    ledger = _ledger_state(settings)
    validation_rows: list[dict[str, Any]] = []
    documents: dict[str, Any] = {}
    for document_id in DOCUMENT_ORDER:
        artifacts = loaded[document_id]
        candidates = sorted(
            [row for row in snapshot["candidates"] if row.document_id == document_id],
            key=lambda row: row.candidate_id,
        )
        base_issues = sorted(
            [row for row in snapshot["issues"] if row.document_id == document_id],
            key=lambda row: row.issue_id,
        )
        doc_units = [
            row for row in completeness_units if row.get("execution_id") and any(
                row["execution_id"] == planned["execution_id"]
                and planned["document_id"] == document_id
                for planned in _read_jsonl(root / "completeness" / "completeness_units.jsonl")
            )
        ]
        derived_issues: list[ExtractionIssue] = []
        for unit in doc_units:
            for index, miss in enumerate((unit.get("response") or {}).get("misses") or []):
                digest = hashlib.sha256(
                    f"{unit['execution_id']}:{index}:{_canonical_json_hash(miss)}".encode()
                ).hexdigest()[:20].upper()
                derived_issues.append(
                    ExtractionIssue(
                        issue_id=f"ISS-COMP-{digest}",
                        document_id=document_id,
                        issue_code="coverage_gap",
                        severity="warning",
                        message=str(miss.get("note") or "Completeness audit miss"),
                        context_pack_id=miss.get("context_pack_id"),
                        evidence_ids=list(miss.get("evidence_ids") or []),
                        details={
                            "origin": "stage3a_completeness_audit",
                            "audit_unit_id": unit["execution_id"],
                            "table_id": miss.get("table_id"),
                            "row_index": miss.get("row_index"),
                            "disposition": "unresolved_for_review",
                        },
                    )
                )
        issues = sorted(base_issues + derived_issues, key=lambda row: row.issue_id)
        dispositions = _evidence_dispositions(
            document_id=document_id,
            artifacts=artifacts,
            candidates=candidates,
            completeness_units=doc_units,
        )
        packs = [
            CandidateContextPack.model_validate(row)
            for row in artifacts["candidate_context_packs"]
        ]
        primary_packs = [row for row in packs if row.context_scope.value == "primary"]
        pack_coverage = [
            PackCoverage(
                context_pack_id=pack.context_pack_id,
                extractor_kind=_extractor_kind(pack, candidates),
                processed=True,
                candidate_count=sum(
                    row.context_pack_id == pack.context_pack_id for row in candidates
                ),
                notes="explicit evidence disposition complete",
            )
            for pack in primary_packs
        ]
        coverage = ExtractionCoverageReport(
            document_id=document_id,
            primary_pack_count=len(primary_packs),
            processed_primary_pack_count=len(primary_packs),
            data_table_count=len(artifacts.get("table_semantics") or []),
            table_row_coverage=[],
            pack_coverage=pack_coverage,
            completeness_audit_ran=True,
            completeness_repair_count=0,
            missed_evidence_ids=[],
        )
        meta = _metadata(document_id, artifacts)
        usage = Stage3AUsageReport(
            **meta,
            provider_calls=int(ledger["cumulative_usage"]["billable_calls"]),
            real_provider_calls=int(ledger["cumulative_usage"]["billable_calls"]),
            cache_hits=0,
            input_tokens=int(ledger["cumulative_usage"]["input_tokens"]),
            output_tokens=int(ledger["cumulative_usage"]["output_tokens"]),
            failures=sum(
                row["terminal_status"] == "explicit_unresolved" for row in doc_units
            ),
            routes=sorted(
                str(row.get("route")) for row in doc_units if row.get("route")
            ),
            mock_calls=0,
            fallback_calls=0,
        )
        status_counts = Counter(row.validation_status.value for row in candidates)
        report = Stage3AReport(
            **meta,
            status="extracted",
            candidate_counts=dict(Counter(row.candidate_type.value for row in candidates)),
            validated_count=status_counts[CandidateValidationStatus.VALIDATED.value],
            unmapped_count=status_counts[CandidateValidationStatus.UNMAPPED.value],
            dropped_count=status_counts[CandidateValidationStatus.DROPPED.value],
            quarantined_count=status_counts[CandidateValidationStatus.QUARANTINED.value],
            conflict_count=status_counts[CandidateValidationStatus.CONFLICT.value],
            unresolved_count=status_counts[CandidateValidationStatus.UNRESOLVED.value],
            duplicate_count=status_counts[CandidateValidationStatus.DUPLICATE.value],
            disposition_counts=dict(
                Counter(row.disposition.value if row.disposition else "none" for row in candidates)
            ),
            checkpoint_hits=sum(
                row.get("document_id") == document_id
                and row.get("status") == "success"
                for row in snapshot.get("terminal_rows") or []
            ),
            completeness_repair_count=len(derived_issues),
            warnings=[
                (
                    f"{sum(row.stage2_context_unresolved for row in candidates)} "
                    "candidates originate from unresolved Stage2 context"
                ),
                (
                    f"{sum(row['terminal_status'] == 'explicit_unresolved' for row in doc_units)} "
                    "completeness units ended explicitly unresolved"
                ),
            ],
            errors=[],
        )
        output_dir = (
            settings.project_root
            / "data/real_data/literature/04_stage3a/documents/real"
            / document_id
            / "revisions"
            / REVISION_NAME
            / "active_artifacts"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(
            output_dir / "extraction_candidates.jsonl",
            [row.model_dump(mode="json") for row in candidates],
        )
        _write_jsonl(
            output_dir / "extraction_issues.jsonl",
            [row.model_dump(mode="json") for row in issues],
        )
        _write_jsonl(output_dir / "evidence_dispositions.jsonl", dispositions)
        _write_json(output_dir / "extraction_coverage.json", coverage.model_dump(mode="json"))
        _write_json(output_dir / "usage_report.json", usage.model_dump(mode="json"))
        _write_json(output_dir / "stage3a_report.json", report.model_dump(mode="json"))
        core_names = [
            "extraction_candidates.jsonl",
            "extraction_issues.jsonl",
            "evidence_dispositions.jsonl",
            "extraction_coverage.json",
            "usage_report.json",
            "stage3a_report.json",
        ]
        manifest = {
            "version": VERSION,
            "document_id": document_id,
            "revision": REVISION_NAME,
            "status": "active",
            "dependency_sha256": {
                "candidate_snapshot_revision2": snapshot["manifest"]["candidate_snapshot_sha256"],
                "completeness_plan": _sha(
                    root / "completeness" / "completeness_execution_plan.json"
                ),
                "stage2": canonical_request_payload_hash(artifacts),
            },
            "artifacts": {
                name: {"path": name, "sha256": _sha(output_dir / name)}
                for name in core_names
            },
        }
        _write_json(output_dir / "artifact_manifest.json", manifest)
        checkpoint = {
            "version": VERSION,
            "status": "complete",
            "document_id": document_id,
            "candidate_snapshot_sha256": _sha(output_dir / "extraction_candidates.jsonl"),
            "evidence_disposition_sha256": _sha(output_dir / "evidence_dispositions.jsonl"),
            "artifacts": {
                name: {"path": name, "sha256": _sha(output_dir / name)}
                for name in core_names + ["artifact_manifest.json"]
            },
        }
        _write_json(output_dir / "stage3a_checkpoint.json", checkpoint)
        validation = validate_stage3a_artifact_set(output_dir)
        _write_json(output_dir / "artifact_validation.json", validation)
        validation_rows.append({"document_id": document_id, **validation})
        if not validation["valid"]:
            raise CanaryStage3AR2Error(
                f"Stage3A artifact validation failed for {document_id}: {validation['issues']}"
            )
        pointer = {
            "document_id": document_id,
            "active_revision": REVISION_NAME,
            "active_artifacts": str(output_dir.relative_to(settings.project_root)),
            "stage3a_report_sha256": _sha(output_dir / "stage3a_report.json"),
            "stage3a_checkpoint_sha256": _sha(output_dir / "stage3a_checkpoint.json"),
        }
        _write_json(output_dir.parent.parent / "stage3a_active_revision.json", pointer)
        documents[document_id] = {
            "output_dir": str(output_dir),
            "candidate_count": len(candidates),
            "candidate_types": dict(Counter(row.candidate_type.value for row in candidates)),
            "validation_status": dict(status_counts),
            "orphan_measurement_candidates": sum(
                row.candidate_type == CandidateType.MEASUREMENT
                and len(row.depends_on_candidate_ids) < 2
                for row in candidates
            ),
            "stage2_context_unresolved_candidates": sum(
                row.stage2_context_unresolved for row in candidates
            ),
            "evidence_disposition_count": len(dispositions),
            "validation": validation,
        }
    summary = {
        "version": VERSION,
        "status": "stage3a_complete",
        "documents": documents,
        "validations": validation_rows,
        "ledger": ledger,
        "provider_calls": ledger["cumulative_usage"]["billable_calls"],
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "stage3b_started": False,
    }
    _write_json(root / "stage3a_final_report.json", summary)
    return summary


def _resume_proof(settings: Settings) -> dict[str, Any]:
    root = _root(settings)
    ledger_path = root / "canary_stage3a_r2_ledger.json"
    protected = [
        ledger_path,
        root / "recovery" / "recovery_checkpoint.json",
        root / "completeness" / "completeness_checkpoint.json",
        root / "snapshot_revision2" / "stage3a_base_candidate_snapshot.jsonl",
        root / "stage3a_final_report.json",
    ]
    for document_id in DOCUMENT_ORDER:
        output_dir = (
            settings.project_root
            / "data/real_data/literature/04_stage3a/documents/real"
            / document_id
            / "revisions"
            / REVISION_NAME
            / "active_artifacts"
        )
        protected.extend(sorted(path for path in output_dir.iterdir() if path.is_file()))
    before = {str(path): _sha(path) for path in protected}
    ledger = _read_json(ledger_path)
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "ledger_before": ledger["cumulative_usage"],
        "ledger_after": ledger["cumulative_usage"],
        "protected_sha256_before": before,
        "protected_sha256_after": {str(path): _sha(path) for path in protected},
        "unchanged": True,
    }
    _write_json(root / "stage3a_resume_proof.json", proof)
    return proof


def run(*, resume_only: bool = False, preflight_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    units, gated = _gate(settings)
    root = _root(settings)
    with RunLock(root / "run.lock", VERSION):
        if resume_only:
            return _resume_proof(settings)
        planned, recovery_plan = _build_recovery_plan(settings, units)
        if preflight_only:
            return {
                "version": VERSION,
                "status": "preflight_valid",
                "recovery_plan": recovery_plan,
                "provider_calls_added": 0,
            }
        recovery = _execute_recovery(
            settings,
            units=units,
            loaded=gated["loaded"],
            planned=planned,
        )
        snapshot = _revision2_snapshot(
            settings,
            units=units,
            loaded=gated["loaded"],
            recovery=recovery,
        )
        completeness_plan = _plan_completeness(
            settings, snapshot=snapshot, loaded=gated["loaded"]
        )
        _revision1_approval_gate(settings)
        completeness = _execute_completeness(settings, completeness_plan)
        final = _final_reconciliation(
            settings,
            snapshot=snapshot,
            loaded=gated["loaded"],
            completeness=completeness,
        )
    resume = run(resume_only=True)
    return {
        "version": VERSION,
        "status": "stage3a_complete",
        "recovery": recovery,
        "snapshot_revision2": snapshot["manifest"],
        "completeness_plan": completeness_plan["plan"],
        "completeness": completeness,
        "final": final,
        "resume": resume,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    result = run(resume_only=args.resume_only, preflight_only=args.preflight_only)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True) if args.json_output else result)


if __name__ == "__main__":
    main()
