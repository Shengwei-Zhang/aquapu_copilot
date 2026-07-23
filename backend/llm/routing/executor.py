"""Unified routed execution, cache, validation, and non-sensitive usage logging."""

import csv
import hashlib
import json
import re
import statistics
import threading
import time
import uuid
from collections import Counter, defaultdict
from datetime import UTC, datetime
from math import ceil
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.models import (
    ModelTier,
    ProviderProvenance,
    RiskLevel,
    RouteDecision,
    RoutedExecutionResult,
    RoutingPolicy,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import DEFAULT_COMPLEXITIES
from backend.llm.routing.router import DeepSeekRouter
from backend.llm.routing.task_types import TaskType

T = TypeVar("T", bound=BaseModel)
_LOG_LOCK = threading.Lock()
ROUTING_USAGE_FIELDS = (
    "request_id",
    "document_id",
    "task_type",
    "complexity",
    "risk_level",
    "provider",
    "model_name",
    "model_tier",
    "thinking_mode",
    "reasoning_effort",
    "routing_policy_version",
    "rationale_codes",
    "input_token_estimate",
    "full_request_token_estimate",
    "soft_input_target_tokens",
    "effective_input_limit",
    "soft_limit_exceeded",
    "overrun_reason",
    "input_tokens",
    "output_tokens",
    "latency_seconds",
    "retry_count",
    "cache_hit",
    "fallback_used",
    "original_model",
    "fallback_model",
    "fallback_reason",
    "quality_degradation_possible",
    "success",
    "error_type",
    "context_split",
    "created_at",
)


class ContextWindowExceeded(RuntimeError):
    """Raised before provider execution when the serialized request is too large."""


class RoutedTextProvider(Protocol):
    last_call_metrics: ProviderCallMetrics | None

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        """Return final content only; never expose reasoning content."""


class RoutedExecutor:
    def __init__(
        self,
        *,
        provider: RoutedTextProvider,
        policy: RoutingPolicy,
        settings: Settings,
    ) -> None:
        self._provider = provider
        self._policy = policy
        self._router = DeepSeekRouter(policy)
        self._settings = settings

    @property
    def policy(self) -> RoutingPolicy:
        return self._policy

    @property
    def router(self) -> DeepSeekRouter:
        return self._router

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        return self._provider.last_call_metrics

    def execute(
        self,
        *,
        context: TaskContext,
        messages: list[dict[str, str]],
        response_model: type[T],
        prompt_version: str,
        schema_version: str,
        allow_model_fallback: bool = False,
        bypass_cache: bool = False,
    ) -> RoutedExecutionResult[T]:
        decision = self._router.route(context)
        decision = decision.model_copy(
            update={
                "allow_model_fallback": (allow_model_fallback and self._policy.allow_model_fallback)
            }
        )
        if decision.model_tier == ModelTier.NONE:
            result = RoutedExecutionResult[T](
                route_decision=decision,
                model_name=None,
                thinking_mode=decision.thinking_mode,
                reasoning_effort=None,
                validation_status=decision.provider,
            )
            self._record(context, result, success=True)
            return result
        structured_messages = _with_response_schema(messages, response_model)
        payload = build_provider_request(decision, structured_messages)
        full_request_tokens, soft_limit_exceeded = validate_request_token_limits(
            decision,
            payload,
        )
        content_hash = _messages_hash(messages)
        cache_key = build_route_cache_key(
            task_type=context.task_type,
            document_id=context.document_id,
            input_content_hash=content_hash,
            prompt_version=prompt_version,
            schema_version=schema_version,
            routing_policy_version=decision.routing_policy_version,
            model_name=str(decision.model_name),
            thinking_mode=decision.thinking_mode,
            reasoning_effort=decision.reasoning_effort,
        )
        cache_path = self._settings.deepseek_routing_cache_dir / f"{cache_key}.json"
        if decision.cache_enabled and cache_path.exists() and not bypass_cache:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            parsed = response_model.model_validate(cached["parsed_result"])
            cached_provenance = [
                ProviderProvenance.model_validate(item).model_copy(
                    update={"cache_hit": True, "billable": False}
                )
                for item in cached.get("provider_provenance", [])
            ]
            result = RoutedExecutionResult[T](
                content=str(cached["content"]),
                parsed_result=parsed,
                route_decision=decision,
                model_name=decision.model_name,
                thinking_mode=decision.thinking_mode,
                reasoning_effort=decision.reasoning_effort,
                cache_hit=True,
                validation_status="validated",
                full_request_token_estimate=full_request_tokens,
                soft_limit_exceeded=soft_limit_exceeded,
                overrun_reason=("semantic_unit_preserved" if soft_limit_exceeded else None),
                provider_provenance=cached_provenance,
            )
            self._record(context, result, success=True)
            return result
        started = time.perf_counter()
        request_hash = _payload_hash(payload)
        try:
            content = self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=decision.timeout_seconds,
                max_retries=decision.max_retries,
            )
            primary_metrics = self._provider.last_call_metrics
            primary_provenance = _provider_provenance(
                decision=decision,
                prompt_version=prompt_version,
                schema_version=schema_version,
                request_hash=request_hash,
                response_content=content,
                metrics=primary_metrics,
                full_request_tokens=full_request_tokens,
                soft_limit_exceeded=soft_limit_exceeded,
            )
            parsed, final_content, repair_provenance = self._parse_or_repair(
                content=content,
                response_model=response_model,
                context=context,
                schema_version=schema_version,
            )
            all_provenance = [primary_provenance, *repair_provenance]
            maximum_request_tokens = max(
                item.full_request_token_estimate for item in all_provenance
            )
            any_soft_limit_exceeded = any(item.soft_limit_exceeded for item in all_provenance)
        except Exception as exc:
            metrics = self._provider.last_call_metrics
            result = RoutedExecutionResult[T](
                route_decision=decision,
                model_name=decision.model_name,
                thinking_mode=decision.thinking_mode,
                reasoning_effort=decision.reasoning_effort,
                latency_seconds=(
                    metrics.latency_seconds
                    if metrics is not None
                    else time.perf_counter() - started
                ),
                input_tokens=metrics.prompt_tokens if metrics else None,
                output_tokens=metrics.completion_tokens if metrics else None,
                retry_count=metrics.retry_count if metrics else 0,
                validation_status="failed",
                error_type=type(exc).__name__,
                fallback_used=False,
                provider_request_id=(metrics.provider_request_id if metrics else None),
                full_request_token_estimate=full_request_tokens,
                soft_limit_exceeded=soft_limit_exceeded,
                overrun_reason=("semantic_unit_preserved" if soft_limit_exceeded else None),
            )
            self._record(context, result, success=False)
            raise
        metrics = self._provider.last_call_metrics
        result = RoutedExecutionResult[T](
            content=final_content,
            parsed_result=parsed,
            route_decision=decision,
            model_name=metrics.model if metrics else decision.model_name,
            thinking_mode=decision.thinking_mode,
            reasoning_effort=decision.reasoning_effort,
            latency_seconds=(
                metrics.latency_seconds if metrics is not None else time.perf_counter() - started
            ),
            input_tokens=metrics.prompt_tokens if metrics else None,
            output_tokens=metrics.completion_tokens if metrics else None,
            retry_count=metrics.retry_count if metrics else 0,
            validation_status="validated",
            provider_request_id=(metrics.provider_request_id if metrics else None),
            full_request_token_estimate=maximum_request_tokens,
            soft_limit_exceeded=any_soft_limit_exceeded,
            overrun_reason=("semantic_unit_preserved" if any_soft_limit_exceeded else None),
            provider_provenance=all_provenance,
        )
        if decision.cache_enabled:
            self._write_cache(
                cache_path,
                final_content,
                parsed,
                result.provider_provenance,
            )
        self._record(context, result, success=True)
        return result

    def _parse_or_repair(
        self,
        *,
        content: str,
        response_model: type[T],
        context: TaskContext,
        schema_version: str,
    ) -> tuple[T, str, list[ProviderProvenance]]:
        try:
            repaired = local_json_repair(content)
            return response_model.model_validate_json(repaired), repaired, []
        except ValueError as exc:
            if context.task_type == TaskType.JSON_REPAIR:
                raise
            validation_error = str(exc)
        repair_context = TaskContext(
            task_type=TaskType.JSON_REPAIR,
            document_id=context.document_id,
            risk_level=RiskLevel.LOW,
            input_token_estimate=max(1, len(content) // 4),
        )
        repair_decision = self._router.route(repair_context)
        repair_decision = repair_decision.model_copy(
            update={
                "max_output_tokens": max(
                    repair_decision.max_output_tokens,
                    min(16384, max(8192, len(content) // 2)),
                )
            }
        )
        repair_messages = [
            {
                "role": "system",
                "content": (
                    "Repair the supplied JSON so it satisfies the given schema. "
                    "Preserve existing facts and evidence; do not invent new values. "
                    "Use explicit not_found fields when required evidence is absent. "
                    "Return one JSON object only."
                ),
            },
            {
                "role": "user",
                "content": (
                    "JSON schema:\n"
                    f"{json.dumps(response_model.model_json_schema(), ensure_ascii=False)}"
                    f"\n\nValidation error:\n{validation_error[:4000]}"
                    f"\n\nInvalid JSON:\n{content}"
                ),
            },
        ]
        repair_payload = build_provider_request(repair_decision, repair_messages)
        repair_tokens, soft_exceeded = validate_request_token_limits(
            repair_decision,
            repair_payload,
        )
        repaired = self._provider.generate_routed(
            repair_payload,
            response_model,
            timeout_seconds=repair_decision.timeout_seconds,
            max_retries=0,
        )
        normalized = local_json_repair(repaired)
        provenance = _provider_provenance(
            decision=repair_decision,
            prompt_version="inline-json-repair-v1",
            schema_version=schema_version,
            request_hash=_payload_hash(repair_payload),
            response_content=repaired,
            metrics=self._provider.last_call_metrics,
            full_request_tokens=repair_tokens,
            soft_limit_exceeded=soft_exceeded,
        )
        return response_model.model_validate_json(normalized), normalized, [provenance]

    def _write_cache(
        self,
        path: Path,
        content: str,
        parsed: BaseModel,
        provenance: list[ProviderProvenance],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".tmp")
        temporary.write_text(
            json.dumps(
                {
                    "content": content,
                    "parsed_result": parsed.model_dump(mode="json"),
                    "provider_provenance": [item.model_dump(mode="json") for item in provenance],
                },
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        temporary.replace(path)

    def _record(
        self,
        context: TaskContext,
        result: RoutedExecutionResult[Any],
        *,
        success: bool,
    ) -> None:
        if not self._settings.deepseek_log_token_usage:
            return
        decision = result.route_decision
        row = {
            "request_id": f"DSR-{uuid.uuid4().hex}",
            "document_id": context.document_id or "",
            "task_type": context.task_type.value,
            "complexity": (context.complexity or DEFAULT_COMPLEXITIES[context.task_type]).value,
            "risk_level": context.risk_level.value,
            "provider": decision.provider,
            "model_name": result.model_name or "",
            "model_tier": decision.model_tier.value,
            "thinking_mode": decision.thinking_mode.value,
            "reasoning_effort": decision.reasoning_effort or "",
            "routing_policy_version": decision.routing_policy_version,
            "rationale_codes": json.dumps(decision.rationale_codes),
            "input_token_estimate": context.input_token_estimate,
            "full_request_token_estimate": result.full_request_token_estimate,
            "soft_input_target_tokens": decision.soft_input_target_tokens or "",
            "effective_input_limit": decision.effective_input_limit or "",
            "soft_limit_exceeded": result.soft_limit_exceeded,
            "overrun_reason": result.overrun_reason or "",
            "input_tokens": result.input_tokens or "",
            "output_tokens": result.output_tokens or "",
            "latency_seconds": round(result.latency_seconds, 6),
            "retry_count": result.retry_count,
            "cache_hit": result.cache_hit,
            "fallback_used": result.fallback_used,
            "original_model": "",
            "fallback_model": "",
            "fallback_reason": "",
            "quality_degradation_possible": False,
            "success": success,
            "error_type": result.error_type or "",
            "context_split": decision.provider == "context_split_required",
            "created_at": datetime.now(UTC).isoformat(),
        }
        path = self._settings.deepseek_routing_usage_path
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LOG_LOCK:
            exists = path.exists()
            with path.open("a", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=ROUTING_USAGE_FIELDS)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)


def _with_response_schema(
    messages: list[dict[str, str]],
    response_model: type[BaseModel],
) -> list[dict[str, str]]:
    """Attach the concrete schema without mutating caller-owned messages."""

    schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
    structured = [dict(message) for message in messages]
    instruction = f"\n\nReturn one JSON object only. It must satisfy this JSON schema:\n{schema}"
    for index in range(len(structured) - 1, -1, -1):
        if structured[index].get("role") == "user":
            structured[index]["content"] = structured[index].get("content", "") + instruction
            break
    else:
        structured.append({"role": "user", "content": instruction.strip()})
    return structured


def build_provider_request(
    decision: RouteDecision,
    messages: list[dict[str, str]],
) -> dict[str, Any]:
    if decision.model_name is None:
        raise ValueError("A model-backed route requires model_name.")
    payload: dict[str, Any] = {
        "model": decision.model_name,
        "messages": messages,
        "max_tokens": decision.max_output_tokens,
        "stream": False,
        "thinking": {"type": decision.thinking_mode.value},
    }
    if decision.response_format:
        payload["response_format"] = {"type": decision.response_format}
    if decision.thinking_mode == ThinkingMode.ENABLED:
        payload["reasoning_effort"] = decision.reasoning_effort
    return payload


def estimate_serialized_request_tokens(payload: dict[str, Any]) -> int:
    """Conservatively estimate the complete serialized provider request."""

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return max(1, ceil(len(serialized) / 3))


def validate_request_token_limits(
    decision: RouteDecision,
    payload: dict[str, Any],
) -> tuple[int, bool]:
    if decision.effective_input_limit is None:
        raise ValueError(f"Route {decision.task_type.value} has no effective model input limit.")
    estimate = estimate_serialized_request_tokens(payload)
    if estimate > decision.effective_input_limit:
        raise ContextWindowExceeded(
            "Serialized request exceeds the routed model effective input limit: "
            f"{estimate} > {decision.effective_input_limit}"
        )
    soft_exceeded = (
        decision.soft_input_target_tokens is not None
        and estimate > decision.soft_input_target_tokens
    )
    return estimate, soft_exceeded


def _provider_provenance(
    *,
    decision: RouteDecision,
    prompt_version: str,
    schema_version: str,
    request_hash: str,
    response_content: str,
    metrics: ProviderCallMetrics | None,
    full_request_tokens: int,
    soft_limit_exceeded: bool,
) -> ProviderProvenance:
    if (
        decision.model_name is None
        or decision.configured_model_alias is None
        or decision.effective_input_limit is None
    ):
        raise ValueError("Model-backed provider provenance is incomplete.")
    return ProviderProvenance(
        provider=decision.provider,
        route_scenario=decision.task_type.value,
        configured_model_alias=decision.configured_model_alias,
        resolved_model_name=(metrics.model if metrics is not None else decision.model_name),
        model_tier=decision.model_tier,
        thinking_mode=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
        prompt_version=prompt_version,
        schema_version=schema_version,
        routing_policy_version=decision.routing_policy_version,
        request_hash=request_hash,
        response_hash=hashlib.sha256(response_content.encode()).hexdigest(),
        input_tokens=metrics.prompt_tokens if metrics else None,
        output_tokens=metrics.completion_tokens if metrics else None,
        full_request_token_estimate=full_request_tokens,
        soft_input_target_tokens=decision.soft_input_target_tokens,
        effective_input_limit=decision.effective_input_limit,
        soft_limit_exceeded=soft_limit_exceeded,
        overrun_reason=("semantic_unit_preserved" if soft_limit_exceeded else None),
    )


def build_route_cache_key(
    *,
    task_type: TaskType,
    document_id: str | None,
    input_content_hash: str,
    prompt_version: str,
    schema_version: str,
    routing_policy_version: str,
    model_name: str,
    thinking_mode: ThinkingMode,
    reasoning_effort: str | None,
) -> str:
    payload = {
        "task_type": task_type.value,
        "document_id": document_id,
        "input_content_hash": input_content_hash,
        "prompt_version": prompt_version,
        "schema_version": schema_version,
        "routing_policy_version": routing_policy_version,
        "model_name": model_name,
        "thinking_mode": thinking_mode.value,
        "reasoning_effort": reasoning_effort,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def local_json_repair(content: str) -> str:
    value = content.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[-1].strip() == "```":
            value = "\n".join(lines[1:-1])
    start = value.find("{")
    end = value.rfind("}")
    if start >= 0 and end >= start:
        value = value[start : end + 1]
    value = re.sub(r",\s*([}\]])", r"\1", value)
    json.loads(value)
    return value


def generate_routing_report(
    usage_path: Path,
    *,
    json_path: Path,
    markdown_path: Path,
) -> dict[str, Any]:
    rows = _read_usage(usage_path)
    latencies = [float(row["latency_seconds"]) for row in rows]
    successes = [row["success"].lower() == "true" for row in rows]
    calls_by_task = Counter(row["task_type"] for row in rows)
    tokens: dict[str, dict[str, int]] = defaultdict(lambda: {"input_tokens": 0, "output_tokens": 0})
    for row in rows:
        model = row["model_name"] or "deterministic"
        tokens[model]["input_tokens"] += _int(row["input_tokens"])
        tokens[model]["output_tokens"] += _int(row["output_tokens"])
    report = {
        "total_routes": len(rows),
        "calls_by_task_type": dict(calls_by_task),
        "flash_calls": sum(row["model_tier"] == "flash" for row in rows),
        "pro_high_calls": sum(
            row["model_tier"] == "pro" and row["reasoning_effort"] == "high" for row in rows
        ),
        "pro_max_calls": sum(
            row["model_tier"] == "pro" and row["reasoning_effort"] == "max" for row in rows
        ),
        "deterministic_tasks": sum(row.get("provider") == "deterministic" for row in rows),
        "visual_preprocessing_tasks": sum(
            row.get("provider") == "vision_preprocessing_required" for row in rows
        ),
        "cache_hit_rate": _rate(rows, "cache_hit"),
        "retry_rate": (
            sum(_int(row["retry_count"]) > 0 for row in rows) / len(rows) if rows else 0.0
        ),
        "failure_rate": (
            sum(not success for success in successes) / len(successes) if successes else 0.0
        ),
        "average_latency_seconds": statistics.fmean(latencies) if latencies else 0.0,
        "p95_latency_seconds": _percentile(latencies, 0.95),
        "tokens_by_model": dict(tokens),
        "routing_escalations": sum(
            "cross_" in row["rationale_codes"]
            or "validation_failure_escalation" in row["rationale_codes"]
            for row in rows
        ),
        "fallback_count": sum(row["fallback_used"].lower() == "true" for row in rows),
        "context_split_count": sum(row["context_split"].lower() == "true" for row in rows),
    }
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown_path.write_text(_report_markdown(report), encoding="utf-8")
    return report


def _messages_hash(messages: list[dict[str, str]]) -> str:
    return hashlib.sha256(
        json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def _payload_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()


def _read_usage(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _rate(rows: list[dict[str, str]], field: str) -> float:
    return sum(row[field].lower() == "true" for row in rows) / len(rows) if rows else 0.0


def _int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 0


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def _report_markdown(report: dict[str, Any]) -> str:
    lines = ["# DeepSeek Routing Report", ""]
    lines.extend(f"- {key}: {value}" for key, value in report.items())
    lines.append("")
    return "\n".join(lines)
