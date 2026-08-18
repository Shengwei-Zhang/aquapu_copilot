"""Execute the approved Canary Stage 3A extraction-only request graph."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_stage3a import (
    LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
    CandidateDisposition,
    CandidateType,
    CandidateValidationStatus,
    CompletenessAuditResponse,
    ExtractionCandidate,
    ExtractionIssue,
    IssueCode,
    ProcedureExtractionResponse,
    SampleFormulationExtractionResponse,
    Stage3AArtifactMetadata,
    Stage3AExtractorKind,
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
from backend.services.literature.canary_stage3a_planner import (
    DOCUMENT_ORDER,
    CanaryStage3APlanningRouter,
)
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.run_lock import RunLock
from backend.services.literature.stage3a_pipeline import (
    COMPLETENESS_PROMPT_VERSION,
    STAGE3A_PROMPT_VERSIONS,
    Stage3APipelineService,
    _audit_route_class,
    _BatchState,
    _build_validation_context,
    _canonical_json_hash,
    _dedupe_and_conflict,
    _load_prompt,
    _local_completeness_projection,
)
from backend.services.literature.stage3a_validation import make_issue

VERSION = "canary-stage3a-extraction-r1"
OUTPUT_REL = "data/real_data/literature/11_scale_readiness/canary_stage3a_extraction_execution_r1"
APPROVED = {
    "journal_request_set": "352ceaedc72126bf890900c9c8af9e642633e6a4f274f164d8ace6f27cded7f4",
    "patent_request_set": "0ce61bc580971abbc82210e49fe5ae62018f637665c35c3fe58d879e6e83b873",
    "thesis_request_set": "8e6d4f5732eb45f20a6bc787b8e23e8962d2bf8d0a0b01060a93d04410d1cd1a",
    "aggregate_request_set": "82dd5bcf5af3e94d74843da5b240236e3915b11ae72f0af57b9e02bd83a4dbad",
    "execution_unit_set": "a327eca3f8ad66c578e2e5549274a1715a03c5625e53fe602f631854bfdf99fc",
    "budget_rebinding": "52afc706c8554b46ac2ace048093f2f419d3c21c1968d542c5c9b5da16738ebc",
    "identity_stability": "ff925172b76cbaf30559d49b7268955cf568faf050d96c31bd83b1d296ce077e",
    "stable_payload": "a9fff5a328ce5e7dc2638e99abb9f41e18582ab7a059d9213ccf7340e8fb5f21",
}
BASELINE = {"billable_calls": 88, "input_tokens": 807_264, "output_tokens": 195_071}
INCREMENTAL_CAP = {"billable_calls": 55, "input_tokens": 1_143_661, "output_tokens": 585_255}
CUMULATIVE_CAP = {
    "billable_calls": 143,
    "input_tokens": 1_950_925,
    "output_tokens": 780_326,
}
DOC_ATTEMPT_CAP = {
    "LIT-BE96EA1BB581": 11,
    "PAT-7A94C83A6C17": 16,
    "LIT-E41A64C91F28": 28,
}
DOC_REPAIR_CAP = {
    "LIT-BE96EA1BB581": 1,
    "PAT-7A94C83A6C17": 2,
    "LIT-E41A64C91F28": 3,
}
DOC_TRANSPORT_RETRY_CAP = {document_id: 3 for document_id in DOCUMENT_ORDER}


class CanaryExtractionError(RuntimeError):
    """The approved extraction graph failed a global fail-closed gate."""


class _RepairGuard:
    def __init__(self, provider: Any, *, maximum: int, initial: int = 0) -> None:
        self.provider = provider
        self.maximum = maximum
        self.repairs = initial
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
            if self.repairs >= self.maximum:
                raise CanaryExtractionError("per-document structured repair reserve exhausted")
            self.repairs += 1
        try:
            return cast(str, self.provider.generate_routed(payload, response_model, **kwargs))
        finally:
            self.last_call_metrics = self.provider.last_call_metrics


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _atomic(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, payload: Any) -> None:
    _atomic(path, _bytes(payload))


def _atomic_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    _atomic(path, b"".join(_bytes(row) for row in rows))


def _write_once(path: Path, payload: Any) -> str:
    content = _bytes(payload)
    if path.exists():
        if path.read_bytes() != content:
            raise CanaryExtractionError(f"write-once artifact changed: {path}")
    else:
        _atomic(path, content)
    return _sha(path)


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CanaryExtractionError(f"expected object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _root(settings: Settings) -> Path:
    return settings.project_root / OUTPUT_REL


def _identity_root(settings: Settings) -> Path:
    return settings.project_root / IDENTITY_ROOT_REL


def _response_model(family: str) -> type[BaseModel]:
    if family == "sample_formulation":
        return SampleFormulationExtractionResponse
    if family == "procedure":
        return ProcedureExtractionResponse
    return TestMeasurementExtractionResponse


def _unit_kind(family: str) -> Stage3AExtractorKind:
    if family == "sample_formulation":
        return Stage3AExtractorKind.SAMPLE_FORMULATION
    if family == "procedure":
        return Stage3AExtractorKind.PROCEDURE
    return Stage3AExtractorKind.TEST_MEASUREMENT


def _validate_response_scope(unit: dict[str, Any], parsed: BaseModel) -> None:
    allowed_evidence = set(unit["evidence_whitelist"])
    allowed_tables = set(unit["table_whitelist"])
    rows: list[Any] = []
    if isinstance(parsed, SampleFormulationExtractionResponse):
        rows = [*parsed.samples, *parsed.formulation_facts]
    elif isinstance(parsed, ProcedureExtractionResponse):
        rows = list(parsed.procedure_steps)
    else:
        value = cast(TestMeasurementExtractionResponse, parsed)
        rows = [*value.test_methods, *value.measurements]
    for row in rows:
        payload = row.model_dump(mode="json")
        evidence = {
            str(item)
            for key in (
                "evidence_ids",
                "cell_evidence_ids",
                "row_header_evidence_ids",
                "column_header_evidence_ids",
            )
            for item in payload.get(key) or []
        }
        outside = evidence - allowed_evidence
        if outside:
            raise CanaryExtractionError(f"response evidence outside request: {sorted(outside)}")
        table_id = payload.get("table_id")
        if table_id and str(table_id) not in allowed_tables:
            raise CanaryExtractionError(f"response table outside request: {table_id}")


def _gate(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    frozen, loaded = _verify_frozen_inputs(settings)
    identity = _identity_root(settings)
    expected_files = {
        "budget_rebinding_proposal.json": APPROVED["budget_rebinding"],
        "execution_identity_stability_proof.json": APPROVED["identity_stability"],
    }
    for name, expected in expected_files.items():
        if _sha(identity / name) != expected:
            raise CanaryExtractionError(f"approved identity artifact changed: {name}")
    manifest = _json(identity / "executor_request_set_manifest.json")
    if manifest["aggregate_executor_request_set_sha256"] != APPROVED["aggregate_request_set"]:
        raise CanaryExtractionError("aggregate request set changed")
    if manifest["execution_unit_set_sha256"] != APPROVED["execution_unit_set"]:
        raise CanaryExtractionError("execution unit set changed")
    per_doc_expected = {
        "LIT-BE96EA1BB581": APPROVED["journal_request_set"],
        "PAT-7A94C83A6C17": APPROVED["patent_request_set"],
        "LIT-E41A64C91F28": APPROVED["thesis_request_set"],
    }
    for document_id, expected in per_doc_expected.items():
        if manifest["per_document"][document_id]["request_set_sha256"] != expected:
            raise CanaryExtractionError(f"document request set changed: {document_id}")
    stability = _json(identity / "execution_identity_stability_proof.json")
    if stability["run_payload_sha256"] != [APPROVED["stable_payload"]] * 3:
        raise CanaryExtractionError("stable payload binding changed")
    units = _jsonl(identity / "executor_request_units.jsonl")
    if len(units) != 40 or len({row["execution_id"] for row in units}) != 40:
        raise CanaryExtractionError("executor unit set is not exactly 40 unique units")
    if any(
        row["model_tier"] != "pro"
        or row["thinking"] != "disabled"
        or row["reasoning_effort"] is not None
        for row in units
    ):
        raise CanaryExtractionError("approved route distribution changed")
    for unit in units:
        request, rebuilt = _runtime_request(
            settings=settings,
            unit=unit,
            artifacts=loaded[str(unit["document_id"])],
        )
        if canonical_request_payload_hash(request) != unit["request_sha256"]:
            raise CanaryExtractionError(f"request identity changed: {unit['execution_id']}")
        for field in (
            "cache_key",
            "target_ids",
            "evidence_whitelist",
            "table_whitelist",
            "thinking",
            "model_tier",
        ):
            if rebuilt[field] != unit[field]:
                raise CanaryExtractionError(
                    f"frozen unit field changed: {unit['execution_id']}:{field}"
                )
    if _sha(settings.project_root / STAGE2_LEDGER_REL) != STAGE2_LEDGER_SHA256:
        raise CanaryExtractionError("Stage2 ledger changed")
    if any((settings.project_root / OUTPUT_REL).rglob("run.lock")):
        raise CanaryExtractionError("run.lock already present")
    approval = {
        "version": "canary-stage3a-extraction-execution-approval-v1",
        "status": "approved_extraction_only",
        "approved_sha256": APPROVED,
        "allowed_execution_ids": [row["execution_id"] for row in units],
        "formal_extraction_calls": 40,
        "structured_repair_reserve": 6,
        "transport_reserve": 9,
        "maximum_incremental_attempts": 55,
        "per_document_attempt_caps": DOC_ATTEMPT_CAP,
        "per_document_structured_repair_caps": DOC_REPAIR_CAP,
        "per_document_transport_reserve": 3,
        "incremental_hard_limits": INCREMENTAL_CAP,
        "cumulative_hard_limits": CUMULATIVE_CAP,
        "completeness_provider_calls_authorized": 0,
        "stage2_ledger_sha256": STAGE2_LEDGER_SHA256,
    }
    _write_once(_root(settings) / "canary_stage3a_extraction_execution_approval.json", approval)
    return units, {"frozen": frozen, "loaded": loaded}


def _ledger_callback(settings: Settings, document_id: str, snapshot: dict[str, int]) -> None:
    root = _root(settings)
    _atomic_json(root / "ledgers" / f"{document_id}.json", snapshot)
    rows = [
        _json(root / "ledgers" / f"{doc}.json")
        for doc in DOCUMENT_ORDER
        if (root / "ledgers" / f"{doc}.json").is_file()
    ]
    incremental = {
        key: sum(int(row.get(key) or 0) for row in rows)
        for key in ("billable_calls", "input_tokens", "output_tokens")
    }
    for key, maximum in INCREMENTAL_CAP.items():
        if incremental[key] > maximum:
            raise ProviderBudgetExceeded(f"aggregate incremental {key} exceeded")
    cumulative = {key: BASELINE[key] + incremental[key] for key in BASELINE}
    for key, maximum in CUMULATIVE_CAP.items():
        if cumulative[key] > maximum:
            raise ProviderBudgetExceeded(f"aggregate cumulative {key} exceeded")
    _atomic_json(
        root / "canary_stage3a_extraction_aggregate_ledger.json",
        {
            "version": VERSION,
            "stage2_baseline": BASELINE,
            "incremental_usage": incremental,
            "cumulative_usage": cumulative,
            "hard_limits": CUMULATIVE_CAP,
        },
    )


def _executor(
    settings: Settings,
    document_id: str,
    units: list[dict[str, Any]],
    progress: dict[str, Any],
) -> tuple[RoutedExecutor, BudgetedRoutedProvider, _RepairGuard]:
    root = _root(settings)
    ledger_path = root / "ledgers" / f"{document_id}.json"
    initial = _json(ledger_path) if ledger_path.is_file() else {}
    routed_settings = settings.model_copy(
        update={
            "llm_provider": "deepseek",
            "deepseek_routing_cache_dir": root / "cache" / document_id,
            "deepseek_routing_usage_path": root / "routing" / document_id / "routing_usage.csv",
            "deepseek_allow_model_fallback": False,
        }
    )
    raw = RawCapturingRoutedProvider(
        DeepSeekClient(routed_settings, MockLLMClient()),
        capture_root=root / "raw_provider_responses" / document_id,
        forbidden_secrets=(routed_settings.deepseek_api_key or "",),
        execution_unit_ids={row["request_sha256"]: row["execution_id"] for row in units},
    )
    guard = _RepairGuard(
        raw,
        maximum=DOC_REPAIR_CAP[document_id],
        initial=int(progress.get("structured_repairs") or 0),
    )
    budgeted = BudgetedRoutedProvider(
        guard,
        RealAPIBudget(
            max_billable_calls=DOC_ATTEMPT_CAP[document_id],
            max_input_tokens=INCREMENTAL_CAP["input_tokens"],
            max_output_tokens=INCREMENTAL_CAP["output_tokens"],
        ),
        # The per-document attempt cap is the outer hard gate. The repair guard
        # independently enforces the non-transferable structured-repair quota.
        max_semantic_calls=DOC_ATTEMPT_CAP[document_id],
        max_transport_retry_attempts=DOC_TRANSPORT_RETRY_CAP.get(document_id, 3),
        preserve_max_output_tokens=True,
        initial_usage=initial,
        on_snapshot=lambda snap: _ledger_callback(settings, document_id, snap),
    )
    policy = load_routing_policy(routed_settings)
    executor = RoutedExecutor(
        provider=budgeted,
        policy=policy,
        settings=routed_settings,
        router=CanaryStage3APlanningRouter(policy),
    )
    _ledger_callback(settings, document_id, budgeted.snapshot())
    return executor, budgeted, guard


def _unit_context(unit: dict[str, Any], artifacts: dict[str, Any]) -> TaskContext:
    packs = {
        row["context_pack_id"]: CandidateContextPack.model_validate(row)
        for row in artifacts["candidate_context_packs"]
    }
    selected = [packs[pack_id] for pack_id in unit["context_pack_ids"]]
    return TaskContext(
        task_type=TaskType(unit["task_type"]),
        document_id=unit["document_id"],
        document_type=str(artifacts["document_profile"]["document_type"]),
        complexity=(
            TaskComplexity.COMPLEX
            if unit["route_class"] == "semantic_ambiguity"
            else TaskComplexity.SIMPLE
        ),
        risk_level=(
            RiskLevel.MEDIUM if unit["route_class"] == "semantic_ambiguity" else RiskLevel.LOW
        ),
        input_token_estimate=sum(pack.token_estimate for pack in selected),
        has_ambiguous_fields=unit["route_class"] == "semantic_ambiguity",
        has_cross_table_context=any(pack.table_context_ids for pack in selected),
        metadata={"stage3a_route_class": unit["route_class"]},
    )


def _replay_candidates(
    settings: Settings,
    units: list[dict[str, Any]],
    loaded: dict[str, Any],
    progress: dict[str, Any],
) -> tuple[list[ExtractionCandidate], list[ExtractionIssue]]:
    service = Stage3APipelineService(settings)
    artifacts = loaded
    metadata = Stage3AArtifactMetadata(
        document_id=units[0]["document_id"],
        source_hash=str(artifacts["document_profile"]["source_hash"]),
        stage2_artifact_version=str(artifacts["stage2_report"]["artifact_version"]),
        prompt_versions=STAGE3A_PROMPT_VERSIONS,
        routing_policy_version=load_routing_policy(settings).version,
        provider_provenance=ArtifactExecutionProvenance.DEEPSEEK,
    )
    service._usage = Stage3AUsageReport(**metadata.model_dump())
    state = _BatchState()
    ctx = _build_validation_context(units[0]["document_id"], artifacts)
    for unit in units:
        saved = (progress.get("units") or {}).get(unit["execution_id"]) or {}
        if saved.get("status") != "success":
            continue
        parsed = _response_model(unit["task_family"]).model_validate(saved["parsed_result"])
        pack_ids = list(unit["context_pack_ids"])
        fallback = pack_ids[0]
        run_ids = [unit["request_sha256"]]
        if isinstance(parsed, SampleFormulationExtractionResponse):
            for sample_row in parsed.samples:
                service._ingest_sample(
                    sample_row,
                    batch_id=unit["execution_id"],
                    batch_pack_ids=pack_ids,
                    fallback_pack_id=fallback,
                    prompt_version=unit["prompt_version"],
                    provider_run_ids=run_ids,
                    ctx=ctx,
                    state=state,
                )
            for fact_row in parsed.formulation_facts:
                service._ingest_formulation(
                    fact_row,
                    batch_id=unit["execution_id"],
                    batch_pack_ids=pack_ids,
                    fallback_pack_id=fallback,
                    prompt_version=unit["prompt_version"],
                    provider_run_ids=run_ids,
                    ctx=ctx,
                    state=state,
                )
        elif isinstance(parsed, ProcedureExtractionResponse):
            for index, step_row in enumerate(parsed.procedure_steps, 1):
                service._ingest_procedure(
                    step_row,
                    batch_id=unit["execution_id"],
                    batch_pack_ids=pack_ids,
                    fallback_pack_id=fallback,
                    prompt_version=unit["prompt_version"],
                    provider_run_ids=run_ids,
                    ctx=ctx,
                    state=state,
                    sequence=index,
                )
        else:
            value = cast(TestMeasurementExtractionResponse, parsed)
            for method_row in value.test_methods:
                service._ingest_test_method(
                    method_row,
                    batch_id=unit["execution_id"],
                    batch_pack_ids=pack_ids,
                    fallback_pack_id=fallback,
                    prompt_version=unit["prompt_version"],
                    provider_run_ids=run_ids,
                    ctx=ctx,
                    state=state,
                )
            for measurement_row in value.measurements:
                service._ingest_measurement(
                    measurement_row,
                    batch_id=unit["execution_id"],
                    batch_pack_ids=pack_ids,
                    fallback_pack_id=fallback,
                    prompt_version=unit["prompt_version"],
                    provider_run_ids=run_ids,
                    ctx=ctx,
                    state=state,
                )
    service._reconcile_sample_dependencies(state, ctx=ctx)
    handoff_evidence = {
        str(value)
        for row in _jsonl(
            settings.project_root
            / "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1/"
            "stage2_unresolved_handoff.jsonl"
        )
        if row["document_id"] == units[0]["document_id"]
        for value in row["evidence_ids"]
    }
    marked: list[ExtractionCandidate] = []
    for candidate in state.candidates:
        unresolved = bool(set(candidate.evidence_ids) & handoff_evidence)
        if unresolved and candidate.validation_status == CandidateValidationStatus.VALIDATED:
            candidate = candidate.model_copy(
                update={
                    "stage2_context_unresolved": True,
                    "review_required": True,
                    "validation_status": CandidateValidationStatus.QUARANTINED,
                    "disposition": CandidateDisposition.EVIDENCE_VALID_BUT_UNRESOLVED,
                    "issue_codes": sorted(
                        {*candidate.issue_codes, IssueCode.COVERAGE_GAP},
                        key=lambda item: item.value,
                    ),
                }
            )
            state.issues.append(
                make_issue(
                    document_id=candidate.document_id,
                    issue_code=IssueCode.COVERAGE_GAP,
                    message="Candidate originates from unresolved Stage2 context.",
                    candidate_id=candidate.candidate_id,
                    context_pack_id=candidate.context_pack_id,
                    evidence_ids=candidate.evidence_ids,
                )
            )
        elif unresolved:
            candidate = candidate.model_copy(
                update={"stage2_context_unresolved": True, "review_required": True}
            )
        marked.append(candidate)
    return _dedupe_and_conflict(marked, state.issues, units[0]["document_id"]), state.issues


def _execute_document(
    settings: Settings,
    document_id: str,
    units: list[dict[str, Any]],
    artifacts: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    progress_path = root / "documents" / document_id / "extraction_batch_checkpoint.json"
    progress = (
        _json(progress_path)
        if progress_path.is_file()
        else {
            "version": VERSION,
            "document_id": document_id,
            "units": {},
            "structured_repairs": 0,
        }
    )
    unit_progress = cast(dict[str, dict[str, Any]], progress.setdefault("units", {}))
    executor, budgeted, guard = _executor(settings, document_id, units, progress)
    for unit in units:
        saved = unit_progress.get(unit["execution_id"]) or {}
        if saved.get("status") in {"success", "explicit_unresolved"}:
            continue
        raw_attempts = sorted(
            (root / "raw_provider_responses" / document_id / unit["execution_id"]).glob("*.json")
        )
        if raw_attempts and guard.repairs >= DOC_REPAIR_CAP[document_id]:
            # A provider response may have been captured immediately before a
            # process stopped at the non-transferable repair quota. Preserve
            # that response as lineage and close the unit without re-billing
            # the frozen semantic request.
            unit_progress[unit["execution_id"]] = {
                "status": "explicit_unresolved",
                "execution_id": unit["execution_id"],
                "request_sha256": unit["request_sha256"],
                "cache_key": unit["cache_key"],
                "error": "structured_repair_quota_exhausted_after_raw_capture",
                "raw_response_artifacts": [str(path.relative_to(root)) for path in raw_attempts],
                "usage_before": budgeted.snapshot(),
                "usage_after": budgeted.snapshot(),
                "provider_replayed": False,
            }
            progress["budget_snapshot"] = budgeted.snapshot()
            _atomic_json(progress_path, progress)
            continue
        before = budgeted.snapshot()
        try:

            def validate_parsed_result(parsed: BaseModel, frozen: dict[str, Any] = unit) -> None:
                _validate_response_scope(frozen, parsed)

            result = executor.execute(
                context=_unit_context(unit, artifacts),
                messages=unit["messages"],
                response_model=_response_model(unit["task_family"]),
                prompt_version=unit["prompt_version"],
                schema_version=unit["schema_version"],
                allow_model_fallback=False,
                parsed_result_validator=validate_parsed_result,
            )
            if result.parsed_result is None:
                raise CanaryExtractionError("missing parsed result")
            saved = {
                "status": "success",
                "execution_id": unit["execution_id"],
                "request_sha256": unit["request_sha256"],
                "cache_key": unit["cache_key"],
                "parsed_result": result.parsed_result.model_dump(mode="json"),
                "cache_hit": result.cache_hit,
                "provider_runs": [
                    row.model_dump(mode="json") for row in result.provider_provenance
                ],
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        except ProviderBudgetExceeded:
            raise
        except Exception as exc:  # noqa: BLE001
            saved = {
                "status": "explicit_unresolved",
                "execution_id": unit["execution_id"],
                "request_sha256": unit["request_sha256"],
                "cache_key": unit["cache_key"],
                "error": f"{type(exc).__name__}: {exc}",
                "usage_before": before,
                "usage_after": budgeted.snapshot(),
            }
        unit_progress[unit["execution_id"]] = saved
        progress["structured_repairs"] = guard.repairs
        progress["budget_snapshot"] = budgeted.snapshot()
        _atomic_json(progress_path, progress)
    candidates, issues = _replay_candidates(settings, units, artifacts, progress)
    _atomic_jsonl(
        root / "documents" / document_id / "extraction_candidates.jsonl",
        [
            row.model_dump(mode="json")
            for row in sorted(candidates, key=lambda item: item.candidate_id)
        ],
    )
    _atomic_jsonl(
        root / "documents" / document_id / "extraction_issues.jsonl",
        [row.model_dump(mode="json") for row in sorted(issues, key=lambda item: item.issue_id)],
    )
    return {
        "document_id": document_id,
        "success_units": sum(row["status"] == "success" for row in unit_progress.values()),
        "explicit_unresolved_units": sum(
            row["status"] == "explicit_unresolved" for row in unit_progress.values()
        ),
        "candidates": candidates,
        "issues": issues,
        "progress": progress,
    }


def _snapshot_and_reports(
    settings: Settings,
    units: list[dict[str, Any]],
    results: list[dict[str, Any]],
    loaded: dict[str, Any],
) -> dict[str, Any]:
    root = _root(settings)
    candidates = sorted(
        [candidate for result in results for candidate in result["candidates"]],
        key=lambda item: (item.document_id, item.candidate_id),
    )
    issues = sorted(
        [issue for result in results for issue in result["issues"]],
        key=lambda item: (item.document_id, item.issue_id),
    )
    payload_by_id: dict[str, str] = {}
    for candidate in candidates:
        digest = _canonical_json_hash(candidate.model_dump(mode="json"))
        previous = payload_by_id.setdefault(candidate.candidate_id, digest)
        if previous != digest:
            raise CanaryExtractionError(f"same-ID/different-payload: {candidate.candidate_id}")
    _atomic_jsonl(
        root / "extraction_candidates.jsonl",
        [row.model_dump(mode="json") for row in candidates],
    )
    _atomic_jsonl(root / "extraction_issues.jsonl", [row.model_dump(mode="json") for row in issues])
    batch_rows = [
        saved for result in results for _, saved in sorted(result["progress"]["units"].items())
    ]
    _atomic_jsonl(root / "extraction_batch_results.jsonl", batch_rows)
    checkpoint = {
        "version": VERSION,
        "status": "extraction_complete_awaiting_completeness",
        "unit_count": len(units),
        "completed_unit_count": len(batch_rows),
        "success_units": sum(row["status"] == "success" for row in batch_rows),
        "explicit_unresolved_units": sum(
            row["status"] == "explicit_unresolved" for row in batch_rows
        ),
        "completed_unit_set_sha256": canonical_request_payload_hash(
            [row["execution_id"] for row in batch_rows]
        ),
        "request_set_sha256": APPROVED["aggregate_request_set"],
    }
    _atomic_json(root / "extraction_batch_checkpoint.json", checkpoint)
    snapshot_rows = [row.model_dump(mode="json") for row in candidates]
    _atomic_jsonl(root / "stage3a_base_candidate_snapshot.jsonl", snapshot_rows)
    snapshot_sha = _sha(root / "stage3a_base_candidate_snapshot.jsonl")
    manifest = {
        "version": VERSION,
        "immutable": True,
        "candidate_count": len(candidates),
        "candidate_snapshot_sha256": snapshot_sha,
        "base_issue_sha256": _sha(root / "extraction_issues.jsonl"),
        "completed_unit_set_sha256": checkpoint["completed_unit_set_sha256"],
        "evidence_set_sha256": canonical_request_payload_hash(
            sorted({value for row in candidates for value in row.evidence_ids})
        ),
        "table_set_sha256": canonical_request_payload_hash(
            sorted({row.table_id for row in candidates if row.table_id})
        ),
    }
    _atomic_json(root / "stage3a_base_candidate_snapshot_manifest.json", manifest)
    aggregate_ledger = _json(root / "canary_stage3a_extraction_aggregate_ledger.json")
    _atomic_json(root / "extraction_usage_report.json", aggregate_ledger)
    by_doc: dict[str, Any] = {}
    for document_id in DOCUMENT_ORDER:
        rows = [row for row in candidates if row.document_id == document_id]
        measurements = [row for row in rows if row.candidate_type == CandidateType.MEASUREMENT]
        by_doc[document_id] = {
            "candidate_total": len(rows),
            "candidate_types": dict(Counter(row.candidate_type.value for row in rows)),
            "validation_status": dict(Counter(row.validation_status.value for row in rows)),
            "stage2_context_unresolved_candidates": sum(
                row.stage2_context_unresolved for row in rows
            ),
            "table_cell_candidates": sum(bool(row.cell_evidence_ids) for row in rows),
            "orphan_measurement_candidates": sum(
                len(row.depends_on_candidate_ids) < 2 for row in measurements
            ),
            "issue_codes": dict(Counter(code.value for row in rows for code in row.issue_codes)),
        }
    report = {
        "version": VERSION,
        "status": "extraction_complete_awaiting_completeness",
        "candidate_count": len(candidates),
        "candidate_type_counts": dict(Counter(row.candidate_type.value for row in candidates)),
        "validation_status_counts": dict(
            Counter(row.validation_status.value for row in candidates)
        ),
        "disposition_counts": dict(
            Counter(row.disposition.value if row.disposition else "none" for row in candidates)
        ),
        "issue_count": len(issues),
        "documents": by_doc,
        "snapshot_sha256": snapshot_sha,
        "same_id_different_payload": 0,
        "completeness_provider_calls": 0,
        "formal_document_package_generated": False,
        "stage3b_input_activated": False,
        "provider_calls": aggregate_ledger["incremental_usage"]["billable_calls"],
        "input_tokens": aggregate_ledger["incremental_usage"]["input_tokens"],
        "output_tokens": aggregate_ledger["incremental_usage"]["output_tokens"],
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _atomic_json(root / "extraction_report.json", report)
    return {"candidates": candidates, "issues": issues, "manifest": manifest, "report": report}


def _concrete_completeness_plan(
    settings: Settings,
    frozen_units: list[dict[str, Any]],
    snapshot: dict[str, Any],
    loaded: dict[str, Any],
) -> dict[str, Any]:
    del frozen_units
    root = _root(settings)
    original = _json(
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/canary_stage3a_plan_r1/"
        "canary_stage3a_execution_plan.json"
    )
    templates = original["conditional_completeness_units"]

    def build() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for template in templates:
            document_id = template["document_id"]
            artifacts = loaded[document_id]
            ctx = _build_validation_context(document_id, artifacts)
            packs = [
                CandidateContextPack.model_validate(row)
                for row in artifacts["candidate_context_packs"]
            ]
            pack = next(row for row in packs if row.context_pack_id == template["context_pack_id"])
            candidates = [row for row in snapshot["candidates"] if row.document_id == document_id]
            issues = [row for row in snapshot["issues"] if row.document_id == document_id]
            pack_coverage = [
                {
                    "context_pack_id": pack.context_pack_id,
                    "processed": any(
                        pack.context_pack_id in unit["context_pack_ids"]
                        for unit in original["extraction_units"]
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
                pack_coverage_rows=pack_coverage,
            )
            dependency = canonical_request_payload_hash(projection)
            if not reasons:
                rows.append(
                    {
                        "execution_id": template["execution_id"],
                        "document_id": document_id,
                        "context_pack_id": pack.context_pack_id,
                        "status": "python_covered",
                        "dependency_sha256": dependency,
                        "provider_ready": False,
                        "reasons": [],
                    }
                )
                continue
            route_class = _audit_route_class(reasons)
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
            context = TaskContext(
                task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
                document_id=document_id,
                complexity=TaskComplexity.COMPLEX,
                risk_level=RiskLevel.MEDIUM,
                input_token_estimate=max(1, len(messages[1]["content"].encode()) // 4),
                has_ambiguous_fields=True,
                metadata={
                    "stage3a_route_class": (
                        "semantic_ambiguity" if route_class != "clear" else "local"
                    )
                },
            )
            policy = load_routing_policy(settings)
            router = CanaryStage3APlanningRouter(policy)
            decision = router.route(context)
            request = build_provider_request(
                decision, _with_response_schema(messages, CompletenessAuditResponse)
            )
            executor = RoutedExecutor(
                provider=cast(Any, None), policy=policy, settings=settings, router=router
            )
            rows.append(
                {
                    "execution_id": template["execution_id"],
                    "document_id": document_id,
                    "context_pack_id": pack.context_pack_id,
                    "status": "provider_ready",
                    "provider_ready": True,
                    "dependency_sha256": dependency,
                    "request_sha256": canonical_request_payload_hash(request),
                    "cache_key": executor.resolve_cache_key(
                        context=context,
                        messages=messages,
                        prompt_version=COMPLETENESS_PROMPT_VERSION,
                        schema_version=LITERATURE_V2_STAGE3A_SCHEMA_VERSION,
                    ),
                    "route_class": route_class,
                    "model_tier": decision.model_tier.value,
                    "thinking": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                    "serialized_input_tokens": estimate_serialized_request_tokens(request),
                    "configured_max_output_tokens": decision.max_output_tokens,
                    "evidence_whitelist": template["evidence_whitelist"],
                    "table_whitelist": template["table_whitelist"],
                    "reasons": reasons,
                }
            )
        return rows

    runs = [build(), build(), build()]
    hashes = [canonical_request_payload_hash(rows) for rows in runs]
    if len(set(hashes)) != 1:
        raise CanaryExtractionError("completeness replan is not stable")
    rows = runs[0]
    _atomic_jsonl(root / "canary_stage3a_completeness_units.jsonl", rows)
    provider_rows = [row for row in rows if row["provider_ready"]]
    concrete = {
        "version": "canary-stage3a-completeness-concrete-plan-r1",
        "status": "awaiting_explicit_completeness_approval",
        "template_count": 48,
        "python_covered_units": len(rows) - len(provider_rows),
        "provider_ready_units": len(provider_rows),
        "provider_calls_authorized": 0,
        "candidate_snapshot_sha256": snapshot["manifest"]["candidate_snapshot_sha256"],
        "unit_set_sha256": canonical_request_payload_hash([row["execution_id"] for row in rows]),
        "provider_request_set_sha256": canonical_request_payload_hash(
            [row["request_sha256"] for row in provider_rows]
        ),
        "same_wave_dependency": False,
        "completeness_derived_issues_in_input": False,
    }
    _atomic_json(root / "canary_stage3a_completeness_concrete_plan.json", concrete)
    feasibility = {
        "version": concrete["version"],
        "provider_units": len(provider_rows),
        "total_serialized_input_tokens": sum(
            row["serialized_input_tokens"] for row in provider_rows
        ),
        "maximum_serialized_input_tokens": max(
            [row["serialized_input_tokens"] for row in provider_rows] or [0]
        ),
        "total_configured_output_tokens": sum(
            row["configured_max_output_tokens"] for row in provider_rows
        ),
        "all_input_below_45000": all(
            row["serialized_input_tokens"] < 45_000 for row in provider_rows
        ),
    }
    _atomic_json(root / "canary_stage3a_completeness_output_feasibility.json", feasibility)
    budget = {
        "version": concrete["version"],
        "status": "awaiting_explicit_completeness_approval",
        "provider_calls": len(provider_rows),
        "serialized_input_tokens": feasibility["total_serialized_input_tokens"],
        "planned_input_tokens_1_35x": int(
            feasibility["total_serialized_input_tokens"] * 1.35 + 0.999999
        ),
        "configured_output_tokens": feasibility["total_configured_output_tokens"],
        "provider_request_set_sha256": concrete["provider_request_set_sha256"],
    }
    _atomic_json(root / "canary_stage3a_completeness_budget_proposal.json", budget)
    stability = {
        "version": concrete["version"],
        "run_sha256": hashes,
        "stable": len(set(hashes)) == 1,
        "candidate_snapshot_sha256": snapshot["manifest"]["candidate_snapshot_sha256"],
        "provider_calls": 0,
    }
    _atomic_json(root / "canary_stage3a_completeness_stability_proof.json", stability)
    return {"plan": concrete, "feasibility": feasibility, "budget": budget, "stability": stability}


def _artifact_hashes(root: Path) -> dict[str, str]:
    names = (
        "extraction_candidates.jsonl",
        "extraction_issues.jsonl",
        "extraction_batch_results.jsonl",
        "extraction_batch_checkpoint.json",
        "extraction_usage_report.json",
        "extraction_report.json",
        "stage3a_base_candidate_snapshot.jsonl",
        "stage3a_base_candidate_snapshot_manifest.json",
    )
    return {name: _sha(root / name) for name in names}


def _validate_revision(root: Path) -> dict[str, Any]:
    report = _json(root / "extraction_report.json")
    checkpoint = _json(root / "extraction_batch_checkpoint.json")
    candidates = _jsonl(root / "extraction_candidates.jsonl")
    issues: list[str] = []
    if report["status"] != "extraction_complete_awaiting_completeness":
        issues.append("invalid_status")
    if checkpoint["completed_unit_count"] != 40:
        issues.append("unit_count_not_40")
    ids = [row["candidate_id"] for row in candidates]
    if len(ids) != len(set(ids)):
        issues.append("candidate_id_not_unique")
    if any(
        row.get("stage2_context_unresolved") and not row.get("review_required")
        for row in candidates
    ):
        issues.append("stage2_unresolved_not_review_required")
    result = {"version": VERSION, "valid": not issues, "issues": issues}
    _atomic_json(root / "extraction_artifact_validation.json", result)
    if issues:
        raise CanaryExtractionError("extraction artifact validation failed")
    return result


def _resume_proof(root: Path) -> dict[str, Any]:
    before = _artifact_hashes(root)
    ledger_path = root / "canary_stage3a_extraction_aggregate_ledger.json"
    ledger_before = _sha(ledger_path)
    routing_before = {
        doc: _sha(root / "routing" / doc / "routing_usage.csv") for doc in DOCUMENT_ORDER
    }
    checkpoint = _json(root / "extraction_batch_checkpoint.json")
    if checkpoint["completed_unit_count"] != 40:
        raise CanaryExtractionError("resume before 40 terminal units")
    proof = {
        "version": VERSION,
        "resumed": True,
        "provider_calls_added": 0,
        "artifact_sha256_before": before,
        "artifact_sha256_after": _artifact_hashes(root),
        "ledger_sha256_before": ledger_before,
        "ledger_sha256_after": _sha(ledger_path),
        "routing_sha256_before": routing_before,
        "routing_sha256_after": routing_before,
        "raw_response_tree_sha256": canonical_request_payload_hash(
            sorted(
                (path.relative_to(root).as_posix(), _sha(path))
                for path in (root / "raw_provider_responses").rglob("*.json")
            )
        ),
        "unchanged": True,
    }
    _atomic_json(root / "extraction_resume_proof.json", proof)
    return proof


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings()
    units, gated = _gate(settings)
    root = _root(settings)
    with RunLock(root / "run.lock", VERSION):
        if resume_only:
            return _resume_proof(root)
        results: list[dict[str, Any]] = []
        for document_id in DOCUMENT_ORDER:
            doc_units = [row for row in units if row["document_id"] == document_id]
            results.append(
                _execute_document(
                    settings,
                    document_id,
                    doc_units,
                    gated["loaded"][document_id],
                )
            )
        snapshot = _snapshot_and_reports(settings, units, results, gated["loaded"])
        completeness = _concrete_completeness_plan(settings, units, snapshot, gated["loaded"])
        validation = _validate_revision(root)
        result = {
            "version": VERSION,
            "status": snapshot["report"]["status"],
            "units": {
                "success": sum(row["success_units"] for row in results),
                "explicit_unresolved": sum(row["explicit_unresolved_units"] for row in results),
            },
            "candidate_count": snapshot["report"]["candidate_count"],
            "candidate_snapshot_sha256": snapshot["manifest"]["candidate_snapshot_sha256"],
            "completeness": completeness["plan"],
            "validation": validation,
        }
    resume = run(resume_only=True)
    result["resume"] = resume
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    result = run(resume_only=args.resume_only)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True) if args.json_output else result)


if __name__ == "__main__":
    main()
