"""Continuously close the six approved Production Expansion R2 Stage 2 jobs."""

from __future__ import annotations

import hashlib
import json
import os
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    LITERATURE_V2_STAGE2_SCHEMA_VERSION,
    ChunkClassificationBatch,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import (
    RoutedExecutor,
    canonical_request_payload_hash,
    estimate_serialized_request_tokens,
)
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.production_expansion_r2_planner import ROUTING_PROFILES
from backend.services.literature.production_jobs import _ProductionProfileRouter
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider
from backend.services.literature.stage2_pipeline import (
    CHUNK_CLASSIFICATION_PROMPT_VERSION,
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

VERSION = "production-expansion-r2-stage2-continuation-v1"
BASELINE = {
    "billable_calls": 121,
    "input_tokens": 962_775,
    "output_tokens": 630_934,
}
HARD_LIMIT = {
    "billable_calls": 350,
    "input_tokens": 8_000_000,
    "output_tokens": 3_000_000,
}
WAVE6_REPORT_SHA = (
    "0206cf7289a2a3ce0d689692b04b14d7eb555f0536b932cf3f28ea39b06fb143"
)
WAVE7_REQUEST_SET_SHA = (
    "0c6aed8b9f6d36a27cc2d03f757e2a0d7f6ecb71cf4edb5388cec522b2a33923"
)
DOCUMENTS = (
    ("LIT-1E9389943453", "JOB-259E56257FE04D7D957D"),
    ("LIT-826764186176", "JOB-B32B17121E5A41629BC2"),
    ("LIT-AAEEF490E221", "JOB-F76EC1274E5D4685B714"),
    ("LIT-6CE9F328EE0B", "JOB-5BF9490478C44AA4BB31"),
    ("PAT-10744598F872", "JOB-810340966F5146E19065"),
    ("PAT-15246AEA7768", "JOB-C958E367FB564861B983"),
)
ALLOWED_TASKS = {
    TaskType.LITERATURE_SECTION_MAP,
    TaskType.TABLE_SEMANTIC_CLASSIFICATION,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS,
}


class ContinuationBoundary(NonBillableProviderPreflightError):
    """One request finished; a later request belongs to the next loop turn."""


class ContinuationScopeViolation(NonBillableProviderPreflightError):
    """The next provider request is outside the approved Stage 2 scope."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _raw_count(root: Path) -> int:
    return sum(1 for path in root.rglob("*.json") if path.is_file())


def _artifact_set_sha(root: Path) -> str:
    rows = [
        (path.relative_to(root).as_posix(), _sha(path))
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "run.lock"
    ]
    encoded = json.dumps(
        rows,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _source_snapshot(settings: Settings) -> dict[str, Any]:
    rows: dict[str, Any] = {}
    for document_id, job_id in DOCUMENTS:
        manifest = settings.literature_job_root / job_id / "source_manifest.csv"
        source_rows = manifest.read_text(encoding="utf-8").splitlines()
        rows[document_id] = {
            "job_id": job_id,
            "source_manifest_path": manifest.as_posix(),
            "source_manifest_sha256": _sha(manifest),
            "source_manifest_lines": len(source_rows),
        }
    return rows


class _ContinuationGuard:
    """Allow one approved Stage 2 request and one optional JSON repair."""

    last_call_metrics: ProviderCallMetrics | None = None

    def __init__(
        self,
        provider: RawCapturingRoutedProvider,
        *,
        document_id: str,
        identity_root: Path,
        known_identities: dict[str, str],
        first_expected: dict[str, str] | None,
        all_document_ids: set[str],
    ) -> None:
        self._provider = provider
        self.document_id = document_id
        self.identity_root = identity_root
        self.known_identities = known_identities
        self.first_expected = first_expected
        self.all_document_ids = all_document_ids
        self.formal_attempted = False
        self.repair_attempts = 0
        self.blocked_downstream: dict[str, Any] | None = None
        self._bound: dict[str, Any] = {}
        self.executed_identity: dict[str, Any] | None = None

    def bind_execution(self, **kwargs: Any) -> None:
        context = kwargs.get("context")
        decision = kwargs.get("decision")
        if context is None or decision is None:
            raise ContinuationScopeViolation("unbound routed request")
        if context.document_id != self.document_id:
            raise ContinuationScopeViolation("cross-document request")
        if decision.provider != "deepseek":
            raise ContinuationScopeViolation("provider is not DeepSeek")
        if decision.model_tier.value not in {"flash", "pro"}:
            raise ContinuationScopeViolation("model tier is outside approval")
        if decision.thinking_mode.value != "disabled":
            raise ContinuationScopeViolation("thinking mode is outside approval")
        if context.task_type not in ALLOWED_TASKS | {TaskType.JSON_REPAIR}:
            raise ContinuationScopeViolation("task is outside Stage 2 continuation")
        self._bound = kwargs
        self._provider.bind_execution(**kwargs)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        request_sha = canonical_request_payload_hash(payload)
        canonical_bound = str(self._bound.get("canonical_request_sha256") or "")
        cache_key = str(self._bound.get("cache_key") or "")
        context = self._bound.get("context")
        decision = self._bound.get("decision")
        if request_sha != canonical_bound:
            raise ContinuationScopeViolation("request identity mismatch")
        if not cache_key or context is None or decision is None:
            raise ContinuationScopeViolation("missing request identity metadata")
        serialized_tokens = estimate_serialized_request_tokens(payload)
        if serialized_tokens >= 45_000:
            raise ContinuationScopeViolation("serialized input exceeds 45k gate")
        payload_text = json.dumps(payload, ensure_ascii=False)
        foreign = sorted(
            candidate
            for candidate in self.all_document_ids - {self.document_id}
            if candidate in payload_text
        )
        if foreign:
            raise ContinuationScopeViolation(f"cross-document payload: {foreign}")
        existing = self.known_identities.get(cache_key)
        if existing is not None and existing != request_sha:
            raise ContinuationScopeViolation("cache collision")
        self.known_identities[cache_key] = request_sha

        task_type = context.task_type
        if task_type == TaskType.JSON_REPAIR:
            if not self.formal_attempted or self.repair_attempts >= 1:
                raise ContinuationScopeViolation("structured repair limit exceeded")
            self.repair_attempts += 1
        elif self.formal_attempted:
            self.blocked_downstream = {
                "canonical_request_sha256": request_sha,
                "cache_key": cache_key,
                "task": task_type.value,
                "serialized_input_tokens": serialized_tokens,
            }
            raise ContinuationBoundary("next deterministic request deferred one loop")
        else:
            if task_type not in ALLOWED_TASKS:
                raise ContinuationScopeViolation("formal task is outside approval")
            if self.first_expected is not None:
                if request_sha != self.first_expected["request_sha"]:
                    raise ContinuationScopeViolation("first request differs from Wave 7")
                if cache_key != self.first_expected["cache_key"]:
                    raise ContinuationScopeViolation("first cache key differs from Wave 7")
            self.formal_attempted = True

        identity = {
            "version": "production-expansion-r2-continuation-request-identity-v1",
            "document_id": self.document_id,
            "task": task_type.value,
            "canonical_request_sha256": request_sha,
            "cache_key": cache_key,
            "provider": decision.provider,
            "model_tier": decision.model_tier.value,
            "thinking_mode": decision.thinking_mode.value,
            "routing_policy_version": decision.routing_policy_version,
            "serialized_input_tokens": serialized_tokens,
            "configured_max_output_tokens": int(payload.get("max_tokens") or 0),
            "target_ids": sorted(
                set(re.findall(r"(?:TBL|BLK|CHK)-[A-Z0-9]+", payload_text))
            ),
            "status": "provider_call_authorized",
            "recorded_before_provider_call": True,
        }
        identity_path = self.identity_root / f"{request_sha}.json"
        if identity_path.exists():
            if json.loads(identity_path.read_text(encoding="utf-8")) != identity:
                raise ContinuationScopeViolation("request identity artifact changed")
        else:
            _atomic(identity_path, identity)
        self.executed_identity = identity
        try:
            return self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=min(max_retries, 2),
            )
        finally:
            self.last_call_metrics = self._provider.last_call_metrics


class _NoCallProvider:
    last_call_metrics: ProviderCallMetrics | None = None
    calls = 0

    def bind_execution(self, **kwargs: Any) -> None:
        del kwargs

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del payload, response_model, timeout_seconds, max_retries
        self.calls += 1
        raise ContinuationScopeViolation("resume attempted a provider call")


def _load_wave7_expected(settings: Settings) -> dict[str, dict[str, str]]:
    path = (
        settings.project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
        / "wave7-plan/production_expansion_r2_wave7_execution_units.jsonl"
    )
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {
        str(row["document_id"]): {
            "request_sha": str(row["canonical_request_sha256"]),
            "cache_key": str(row["cache_key"]),
        }
        for row in rows
    }


def _remaining_budget() -> RealAPIBudget:
    return RealAPIBudget(
        max_billable_calls=HARD_LIMIT["billable_calls"] - BASELINE["billable_calls"],
        max_input_tokens=HARD_LIMIT["input_tokens"] - BASELINE["input_tokens"],
        max_output_tokens=HARD_LIMIT["output_tokens"] - BASELINE["output_tokens"],
    )


def _cumulative(additional: dict[str, int]) -> dict[str, int]:
    return {
        key: BASELINE[key] + int(additional[key])
        for key in ("billable_calls", "input_tokens", "output_tokens")
    }


def _apply_zero_call_remediations(
    settings: Settings,
    output_root: Path,
) -> set[str]:
    """Apply tightly bound deterministic closure to terminal local failures."""

    remediation_root = output_root / "deterministic_remediation"
    remediated = {"LIT-826764186176"}
    oversized_artifact = {
        "version": "oversized-single-chunk-explicit-unresolved-v1",
        "document_id": "LIT-826764186176",
        "source_error": (
            "ContextWindowExceeded: Serialized request exceeds the routed model "
            "effective input limit: 38963 > 37683"
        ),
        "disposition": "explicit_unresolved_ambiguous_review_required",
        "chunk_text_changed": False,
        "evidence_changed": False,
        "provider_calls": 0,
    }
    oversized_path = remediation_root / "LIT-826764186176.json"
    if oversized_path.exists():
        if json.loads(oversized_path.read_text(encoding="utf-8")) != oversized_artifact:
            raise RuntimeError("oversized chunk remediation artifact changed")
    else:
        _atomic(oversized_path, oversized_artifact)

    document_id = "LIT-6CE9F328EE0B"
    job_root = settings.literature_job_root / "JOB-5BF9490478C44AA4BB31"
    raw_root = job_root / "raw_provider_responses_r2_stage2_continuation_r1"
    request_sha = "f9a75601a1d4d766dfa3977fcb01aa739a469a97e661b28509203a161fea5e00"
    expected_raw_sha = (
        "c449a7405e534e270dc56dd0826de8a740345894b17e8b7c3c495a9078f9c252"
    )
    captures = []
    for path in raw_root.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("canonical_request_sha256") == request_sha:
            captures.append((path, payload))
    if len(captures) != 1:
        raise RuntimeError("expected exactly one bound thesis raw response")
    raw_path, raw_capture = captures[0]
    if raw_capture.get("raw_content_sha256") != expected_raw_sha:
        raise RuntimeError("thesis raw response hash changed")
    raw = str(raw_capture["raw_final_content"])
    old = 'categories: ["discussion_only"] and'
    new = 'categories: [\\"discussion_only\\"] and'
    if raw.count(old) != 1:
        raise RuntimeError("thesis deterministic quote repair is not uniquely applicable")
    repaired = raw.replace(old, new)
    parsed = ChunkClassificationBatch.model_validate_json(repaired)
    identity = json.loads(
        (
            output_root / "request_identities" / f"{request_sha}.json"
        ).read_text(encoding="utf-8")
    )
    if {row.chunk_id for row in parsed.results} != set(identity["target_ids"]):
        raise RuntimeError("thesis repaired response target coverage changed")
    cache_key = str(identity["cache_key"])
    response_sha = hashlib.sha256(repaired.encode("utf-8")).hexdigest()
    cache_payload = {
        "content": repaired,
        "parsed_result": parsed.model_dump(mode="json"),
        "provider_provenance": [
            {
                "provider": "deepseek",
                "route_scenario": TaskType.LITERATURE_CHUNK_CLASSIFICATION.value,
                "configured_model_alias": "deepseek-flash",
                "resolved_model_name": str(raw_capture["model"]),
                "model_tier": "flash",
                "thinking_mode": "disabled",
                "reasoning_effort": None,
                "prompt_version": CHUNK_CLASSIFICATION_PROMPT_VERSION,
                "schema_version": LITERATURE_V2_STAGE2_SCHEMA_VERSION,
                "routing_policy_version": "ds-routing-v1.4",
                "request_hash": request_sha,
                "response_hash": response_sha,
                "cache_hit": False,
                "input_tokens": raw_capture["provider_usage"]["input_tokens"],
                "output_tokens": raw_capture["provider_usage"]["output_tokens"],
                "billable": True,
                "full_request_token_estimate": int(identity["serialized_input_tokens"]),
                "soft_input_target_tokens": 8_000,
                "effective_input_limit": 54_067,
                "soft_limit_exceeded": True,
                "overrun_reason": "semantic_unit_preserved",
            }
        ],
    }
    cache_path = job_root / "cache" / f"{cache_key}.json"
    if cache_path.exists():
        if json.loads(cache_path.read_text(encoding="utf-8")) != cache_payload:
            raise RuntimeError("thesis deterministic repair cache changed")
    else:
        _atomic(cache_path, cache_payload)
    repair_artifact = {
        "version": "json-string-quote-escape-v1",
        "document_id": document_id,
        "canonical_request_sha256": request_sha,
        "cache_key": cache_key,
        "raw_response_artifact_path": raw_path.as_posix(),
        "raw_response_artifact_sha256": _sha(raw_path),
        "raw_content_sha256": expected_raw_sha,
        "canonical_content_sha256": response_sha,
        "replacement_count": 1,
        "replacement": "escape one embedded category label inside the verbatim reason",
        "target_coverage": f"{len(parsed.results)}/{len(identity['target_ids'])}",
        "semantic_fields_changed": False,
        "reason_text_changed": False,
        "provider_calls": 0,
    }
    repair_path = remediation_root / f"{document_id}.json"
    if repair_path.exists():
        if json.loads(repair_path.read_text(encoding="utf-8")) != repair_artifact:
            raise RuntimeError("thesis deterministic repair artifact changed")
    else:
        _atomic(repair_path, repair_artifact)

    evidence_request_sha = (
        "49af2999b1e9ca8e280a0386c9ca9302a4dc2d33406c657514e9d4b2ab49305c"
    )
    evidence_raw_sha = (
        "215e452c03c8f8cc5136e4b96292fc229ebfc9e271791d9c2ee475b43c368253"
    )
    evidence_captures = []
    for path in raw_root.rglob("*.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("canonical_request_sha256") == evidence_request_sha:
            evidence_captures.append((path, payload))
    if len(evidence_captures) != 1:
        raise RuntimeError("expected exactly one bound out-of-pack evidence response")
    evidence_raw_path, evidence_capture = evidence_captures[0]
    if evidence_capture.get("raw_content_sha256") != evidence_raw_sha:
        raise RuntimeError("out-of-pack evidence raw response hash changed")
    evidence_batch = ChunkClassificationBatch.model_validate_json(
        str(evidence_capture["raw_final_content"])
    )
    affected = [
        row
        for row in evidence_batch.results
        if row.chunk_id == "CHK-BB507B57D2879B239DB7"
    ]
    if len(affected) != 1:
        raise RuntimeError("bound out-of-pack chunk target changed")
    evidence_artifact = {
        "version": "chunk-evidence-closure-isolation-v1",
        "document_id": document_id,
        "canonical_request_sha256": evidence_request_sha,
        "cache_key": "8d0622e8140feb82ea36740d4f173621da119643e5e4b7459eb690adf5535d8b",
        "raw_response_artifact_path": evidence_raw_path.as_posix(),
        "raw_response_artifact_sha256": _sha(evidence_raw_path),
        "raw_content_sha256": evidence_raw_sha,
        "affected_chunk_ids": ["CHK-BB507B57D2879B239DB7"],
        "original_batch_target_count": len(evidence_batch.results),
        "disposition": "explicit_unresolved_out_of_pack_evidence",
        "raw_provider_record_changed": False,
        "borrowed_evidence": False,
        "semantic_assertion_promoted": False,
        "provider_calls": 0,
    }
    evidence_path = remediation_root / f"{document_id}_chunk_evidence_isolation.json"
    if evidence_path.exists():
        if json.loads(evidence_path.read_text(encoding="utf-8")) != evidence_artifact:
            raise RuntimeError("chunk evidence isolation artifact changed")
    else:
        _atomic(evidence_path, evidence_artifact)
    remediated.add(document_id)
    return remediated


def run() -> dict[str, Any]:
    settings = Settings()
    project_root = settings.project_root
    wave6_report = (
        project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
        / "wave6-plan/execution/production_expansion_r2_wave6_execution_report.json"
    )
    if _sha(wave6_report) != WAVE6_REPORT_SHA:
        raise RuntimeError("Wave 6 report changed before continuation")
    wave7_manifest = (
        project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
        / "wave7-plan/production_expansion_r2_wave7_request_manifest.json"
    )
    if json.loads(wave7_manifest.read_text(encoding="utf-8")).get(
        "request_set_sha256"
    ) != WAVE7_REQUEST_SET_SHA:
        raise RuntimeError("Wave 7 request set changed before continuation")
    if list(project_root.rglob("run.lock")):
        raise RuntimeError("active run.lock blocks Stage 2 continuation")

    output_root = (
        project_root
        / "data/real_data/literature/11_scale_readiness/production_expansion_r2"
        / "stage2-continuation-r1"
    )
    source_snapshot = _source_snapshot(settings)
    approval = {
        "version": "production-expansion-r2-stage2-continuation-approval-v1",
        "status": "approved",
        "approved_documents": [row[0] for row in DOCUMENTS],
        "approved_stage": "stage2_only_until_all_valid",
        "baseline": BASELINE,
        "cumulative_hard_limit": HARD_LIMIT,
        "allowed_routes": ["flash/disabled", "pro/disabled"],
        "pro_high_allowed": False,
        "structured_repair_per_request": 1,
        "transport_retries_per_request": 2,
        "mock_fallback_ocr": [0, 0, 0],
        "wave6_report_sha256": WAVE6_REPORT_SHA,
        "initial_request_set_sha256": WAVE7_REQUEST_SET_SHA,
        "source_snapshot": source_snapshot,
    }
    expected = _load_wave7_expected(settings)
    all_document_ids = {row[0] for row in DOCUMENTS}
    approval_path = output_root / "stage2_continuation_approval.json"
    checkpoint_path = output_root / "stage2_continuation_checkpoint.json"
    if output_root.exists():
        if not approval_path.is_file() or not checkpoint_path.is_file():
            raise RuntimeError("continuation revision is incomplete and not resumable")
        if json.loads(approval_path.read_text(encoding="utf-8")) != approval:
            raise RuntimeError("continuation approval changed before resume")
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
        additional = {
            key: int(value)
            for key, value in checkpoint["additional_usage"].items()
        }
        per_document = checkpoint["documents"]
        sequence = int(checkpoint["sequence"])
        for iteration_path in sorted((output_root / "iterations").glob("*.json")):
            iteration = json.loads(iteration_path.read_text(encoding="utf-8"))
            iteration_sequence = int(iteration["sequence"])
            if iteration_sequence <= sequence:
                continue
            document_id = str(iteration["document_id"])
            delta = iteration["usage_delta"]
            row = per_document[document_id]
            identity = iteration.get("executed_identity")
            if identity and identity.get("task") != TaskType.JSON_REPAIR.value:
                row["formal_requests"] += 1
            row["structured_repairs"] += max(0, int(delta["semantic_calls"]) - 1)
            row["transport_retries"] += int(delta["transport_retry_attempts"])
            for key in ("billable_calls", "input_tokens", "output_tokens"):
                row["usage"][key] += int(delta[key])
            if iteration["validation"].get("valid"):
                row["status"] = "stage2_valid"
            elif iteration.get("blocked_downstream") is not None:
                row["status"] = "continuing"
            else:
                row["status"] = "explicit_unresolved_provider_or_validation"
            for key in additional:
                additional[key] += int(delta[key])
            sequence = iteration_sequence
    else:
        _atomic(approval_path, approval)
        additional = {
            "billable_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "semantic_calls": 0,
            "transport_retry_attempts": 0,
        }
        per_document = {
            document_id: {
                "status": "pending",
                "formal_requests": 0,
                "structured_repairs": 0,
                "transport_retries": 0,
                "raw_captures": 0,
                "usage": {
                    "billable_calls": 0,
                    "input_tokens": 0,
                    "output_tokens": 0,
                },
                "issues": [],
            }
            for document_id, _ in DOCUMENTS
        }
        sequence = 0

    identities: dict[str, str] = {}
    for identity_path in sorted((output_root / "request_identities").glob("*.json")):
        identity = json.loads(identity_path.read_text(encoding="utf-8"))
        cache_key = str(identity["cache_key"])
        request_sha = str(identity["canonical_request_sha256"])
        existing = identities.get(cache_key)
        if existing is not None and existing != request_sha:
            raise RuntimeError("persisted continuation cache collision")
        identities[cache_key] = request_sha
    remediated_docs = _apply_zero_call_remediations(settings, output_root)
    first_pending = {
        document_id
        for document_id, row in per_document.items()
        if int(row["formal_requests"]) == 0
    }
    active = [
        (document_id, job_id)
        for document_id, job_id in DOCUMENTS
        if not validate_stage2_artifact_set(
            settings.literature_v2_stage2_root / "real" / document_id
        ).get("valid")
        and (
            not str(per_document[document_id]["status"]).startswith(
                "explicit_unresolved"
            )
            or document_id in remediated_docs
        )
    ]
    for document_id, job_id in DOCUMENTS:
        per_document[document_id]["raw_captures"] = _raw_count(
            settings.literature_job_root
            / job_id
            / "raw_provider_responses_r2_stage2_continuation_r1"
        )
    while active:
        next_active: list[tuple[str, str]] = []
        progress = False
        for document_id, job_id in active:
            sequence += 1
            job_root = settings.literature_job_root / job_id
            raw_root = job_root / "raw_provider_responses_r2_stage2_continuation_r1"
            raw_before = _raw_count(raw_root)
            routed = settings.model_copy(
                update={
                    "aquapu_allow_real_api": True,
                    "llm_provider": "deepseek",
                    "deepseek_routing_cache_dir": job_root / "cache",
                    "deepseek_routing_usage_path": output_root
                    / f"{document_id}_routing_usage.csv",
                    "deepseek_allow_model_fallback": False,
                }
            )
            raw = RawCapturingRoutedProvider(
                DeepSeekClient(routed, MockLLMClient()),
                capture_root=raw_root,
                forbidden_secrets=(str(routed.deepseek_api_key or ""),),
            )
            guard = _ContinuationGuard(
                raw,
                document_id=document_id,
                identity_root=output_root / "request_identities",
                known_identities=identities,
                first_expected=(expected[document_id] if document_id in first_pending else None),
                all_document_ids=all_document_ids,
            )
            previous = dict(additional)
            budgeted = BudgetedRoutedProvider(
                guard,
                _remaining_budget(),
                initial_usage=additional,
                max_transport_retry_attempts=(
                    int(additional["transport_retry_attempts"]) + 2
                ),
                preserve_max_output_tokens=True,
            )
            executor = RoutedExecutor(
                provider=budgeted,
                policy=load_routing_policy(routed),
                settings=routed,
                router=_ProductionProfileRouter(routed, ROUTING_PROFILES[document_id]),
            )
            result = Stage2PipelineService(routed, executor=executor).run(
                manifest_path=job_root / "source_manifest.csv",
                document_id=document_id,
                mode="real",
                stop_after="classification",
                resume=True,
                allow_real_api=True,
                budget=budgeted.budget,
            )
            additional = budgeted.snapshot()
            delta = {
                key: int(additional[key]) - int(previous[key])
                for key in additional
            }
            row = per_document[document_id]
            row["formal_requests"] += int(guard.formal_attempted)
            row["structured_repairs"] += guard.repair_attempts
            row["transport_retries"] += delta["transport_retry_attempts"]
            row["raw_captures"] += _raw_count(raw_root) - raw_before
            for key in ("billable_calls", "input_tokens", "output_tokens"):
                row["usage"][key] += delta[key]
            first_pending.discard(document_id)
            validation = validate_stage2_artifact_set(result.output_dir)
            iteration = {
                "version": "production-expansion-r2-continuation-iteration-v1",
                "sequence": sequence,
                "document_id": document_id,
                "result_status": result.report.status,
                "resumed": result.resumed,
                "validation": validation,
                "executed_identity": guard.executed_identity,
                "blocked_downstream": guard.blocked_downstream,
                "usage_delta": delta,
                "cumulative_usage": _cumulative(additional),
                "errors": result.report.errors,
            }
            _atomic(
                output_root / "iterations" / f"{sequence:04d}_{document_id}.json",
                iteration,
            )
            if validation.get("valid"):
                row["status"] = "stage2_valid"
                row["artifact_dir"] = result.output_dir.as_posix()
                row["artifact_set_sha256"] = _artifact_set_sha(result.output_dir)
                progress = True
            elif guard.blocked_downstream is not None:
                row["status"] = "continuing"
                next_active.append((document_id, job_id))
                progress = True
            elif guard.formal_attempted:
                row["status"] = "explicit_unresolved_provider_or_validation"
                row["issues"].extend(result.report.errors)
                progress = True
            else:
                row["status"] = "explicit_unresolved_local_failure"
                row["issues"].extend(result.report.errors)
            checkpoint = {
                "version": "production-expansion-r2-stage2-continuation-checkpoint-v1",
                "sequence": sequence,
                "additional_usage": additional,
                "cumulative_usage": _cumulative(additional),
                "documents": per_document,
                "active_documents": [item[0] for item in next_active]
                + [item[0] for item in active if item[0] != document_id],
                "request_identity_count": len(identities),
                "updated_at": datetime.now(UTC).isoformat(),
            }
            _atomic(output_root / "stage2_continuation_checkpoint.json", checkpoint)
            cumulative = _cumulative(additional)
            if any(cumulative[key] > HARD_LIMIT[key] for key in HARD_LIMIT):
                raise RuntimeError("Stage 2 continuation aggregate hard limit exceeded")
            print(
                json.dumps(
                    {
                        "sequence": sequence,
                        "document_id": document_id,
                        "status": row["status"],
                        "usage_delta": delta,
                        "cumulative": cumulative,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if not next_active:
            break
        if not progress:
            break
        active = next_active

    validators = {
        document_id: validate_stage2_artifact_set(
            settings.literature_v2_stage2_root / "real" / document_id
        )
        for document_id, _ in DOCUMENTS
    }
    all_valid = all(result.get("valid") for result in validators.values())
    resume_rows: dict[str, Any] = {}
    resume_calls = 0
    if all_valid:
        before = dict(additional)
        for document_id, job_id in DOCUMENTS:
            no_call = _NoCallProvider()
            routed = settings.model_copy(
                update={
                    "aquapu_allow_real_api": True,
                    "llm_provider": "deepseek",
                    "deepseek_routing_cache_dir": settings.literature_job_root
                    / job_id
                    / "cache",
                    "deepseek_allow_model_fallback": False,
                }
            )
            executor = RoutedExecutor(
                provider=no_call,
                policy=load_routing_policy(routed),
                settings=routed,
                router=_ProductionProfileRouter(routed, ROUTING_PROFILES[document_id]),
            )
            resumed = Stage2PipelineService(routed, executor=executor).run(
                manifest_path=settings.literature_job_root / job_id / "source_manifest.csv",
                document_id=document_id,
                mode="real",
                stop_after="classification",
                resume=True,
                allow_real_api=True,
                budget=RealAPIBudget(
                    max_billable_calls=1,
                    max_input_tokens=1,
                    max_output_tokens=1,
                ),
            )
            resume_calls += no_call.calls
            resume_rows[document_id] = {
                "resumed": resumed.resumed,
                "provider_calls": no_call.calls,
                "artifact_set_sha256": _artifact_set_sha(resumed.output_dir),
            }
        if additional != before:
            raise RuntimeError("resume changed continuation ledger")
        if resume_calls:
            raise RuntimeError("Stage2-only resume attempted provider calls")

    report = {
        "version": VERSION,
        "status": "completed" if all_valid else "completed_with_explicit_unresolved",
        "baseline": BASELINE,
        "additional_usage": additional,
        "cumulative_usage": _cumulative(additional),
        "hard_limit": HARD_LIMIT,
        "documents": per_document,
        "validators": validators,
        "all_stage2_valid": all_valid,
        "request_identity_count": len(identities),
        "raw_capture_count": sum(
            int(row["raw_captures"]) for row in per_document.values()
        ),
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "reasoning_content_used_as_answer": False,
        "resume": {
            "executed": all_valid,
            "provider_calls": resume_calls,
            "documents": resume_rows,
        },
        "source_snapshot": source_snapshot,
        "run_lock_present": bool(list(project_root.rglob("run.lock"))),
        "completed_at": datetime.now(UTC).isoformat(),
        "next_stage": "stopped_before_stage3a",
    }
    report_path = output_root / "stage2_continuation_report.json"
    if report_path.exists():
        revision = 2
        while (
            output_root / f"stage2_continuation_report_revision{revision}.json"
        ).exists():
            revision += 1
        report_path = output_root / f"stage2_continuation_report_revision{revision}.json"
    _atomic(report_path, report)
    return {
        "report_path": report_path.as_posix(),
        "report_sha256": _sha(report_path),
        "status": report["status"],
        "all_stage2_valid": all_valid,
        "additional_usage": additional,
        "cumulative_usage": report["cumulative_usage"],
        "document_statuses": {
            document_id: row["status"] for document_id, row in per_document.items()
        },
        "request_identity_count": len(identities),
        "raw_capture_count": report["raw_capture_count"],
        "resume_provider_calls": resume_calls,
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
