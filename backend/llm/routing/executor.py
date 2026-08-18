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
from collections.abc import Callable
from datetime import UTC, datetime
from math import ceil, floor
from pathlib import Path
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.empty_completion import (
    EmptyCompletionClass,
    EmptyCompletionError,
    EmptyCompletionMeta,
    sanitize_failure_record,
)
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
REQUEST_PAYLOAD_HASH_VERSION = "request-payload-hash-v1"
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


class RouteResolver(Protocol):
    """Small router protocol used by scoped execution profiles."""

    def route(self, context: TaskContext) -> RouteDecision:
        """Return the frozen route for one semantic request."""


class RoutedExecutor:
    def __init__(
        self,
        *,
        provider: RoutedTextProvider,
        policy: RoutingPolicy,
        settings: Settings,
        router: RouteResolver | None = None,
    ) -> None:
        self._provider = provider
        self._policy = policy
        self._router: RouteResolver = router or DeepSeekRouter(policy)
        self._settings = settings

    @property
    def policy(self) -> RoutingPolicy:
        return self._policy

    @property
    def router(self) -> RouteResolver:
        return self._router

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        return self._provider.last_call_metrics

    def resolve_cache_key(
        self,
        *,
        context: TaskContext,
        messages: list[dict[str, str]],
        prompt_version: str,
        schema_version: str,
    ) -> str:
        """Use the executor's production cache-key path without executing a call."""

        decision = self._router.route(context)
        return build_route_cache_key(
            task_type=context.task_type,
            document_id=context.document_id,
            input_content_hash=_messages_hash(messages),
            prompt_version=prompt_version,
            schema_version=schema_version,
            routing_policy_version=decision.routing_policy_version,
            model_name=str(decision.model_name),
            thinking_mode=decision.thinking_mode,
            reasoning_effort=decision.reasoning_effort,
        )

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
        write_cache: bool = True,
        parsed_result_validator: Callable[[T], None] | None = None,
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
        cache_key = self.resolve_cache_key(
            context=context,
            messages=messages,
            prompt_version=prompt_version,
            schema_version=schema_version,
        )
        cache_path = self._settings.deepseek_routing_cache_dir / f"{cache_key}.json"
        if decision.cache_enabled and cache_path.exists() and not bypass_cache:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            cached_content = str(cached.get("content") or "")
            if not cached_content.strip() or cached.get("invalid_empty_completion"):
                # Never treat empty/invalid completions as successful cache hits.
                cache_path.unlink(missing_ok=True)
            else:
                parsed = response_model.model_validate(cached["parsed_result"])
                if parsed_result_validator is not None:
                    parsed_result_validator(parsed)
                cached_provenance = [
                    ProviderProvenance.model_validate(item).model_copy(
                        update={"cache_hit": True, "billable": False}
                    )
                    for item in cached.get("provider_provenance", [])
                ]
                result = RoutedExecutionResult[T](
                    content=cached_content,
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
        request_hash = canonical_request_payload_hash(payload)
        bind_execution = getattr(self._provider, "bind_execution", None)
        if callable(bind_execution):
            bind_execution(
                context=context,
                decision=decision,
                canonical_request_sha256=request_hash,
                cache_key=cache_key,
            )
        try:
            content = self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=decision.timeout_seconds,
                max_retries=decision.max_retries,
            )
            if not isinstance(content, str) or not content.strip():
                raise EmptyCompletionError(
                    "empty content rejected before JSON repair",
                    meta=_meta_from_metrics(
                        self._provider.last_call_metrics,
                        request_hash=request_hash,
                        decision=decision,
                        full_request_tokens=full_request_tokens,
                    ),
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
            if parsed_result_validator is not None:
                parsed_result_validator(parsed)
            all_provenance = [primary_provenance, *repair_provenance]
            maximum_request_tokens = max(
                item.full_request_token_estimate for item in all_provenance
            )
            any_soft_limit_exceeded = any(item.soft_limit_exceeded for item in all_provenance)
        except EmptyCompletionError as exc:
            metrics = self._provider.last_call_metrics
            exc.meta = exc.meta.model_copy(
                update={
                    "request_hash": request_hash,
                    "route_scenario": decision.task_type.value,
                    "resolved_model": decision.model_name,
                    "model_tier": decision.model_tier.value,
                    "thinking_enabled": decision.thinking_mode == ThinkingMode.ENABLED,
                    "thinking_level": decision.reasoning_effort,
                    "input_token_estimate": context.input_token_estimate,
                    "configured_max_output_tokens": decision.max_output_tokens,
                    "recovery_branch": (context.metadata or {}).get("recovery_branch"),
                }
            )
            self._write_provider_failure(context, exc.meta)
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
                error_type="EmptyCompletionError",
                fallback_used=False,
                provider_request_id=(metrics.provider_request_id if metrics else None),
                full_request_token_estimate=full_request_tokens,
                soft_limit_exceeded=soft_limit_exceeded,
                overrun_reason=("semantic_unit_preserved" if soft_limit_exceeded else None),
            )
            self._record(context, result, success=False)
            raise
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
        if write_cache and decision.cache_enabled and final_content.strip():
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
            if (context.metadata or {}).get("strict_no_recovery"):
                return response_model.model_validate_json(content), content, []
            repaired = local_json_repair(content)
            return response_model.model_validate_json(repaired), repaired, []
        except ValueError as first_exc:
            if context.task_type == TaskType.JSON_REPAIR:
                raise
            if (context.metadata or {}).get("strict_no_recovery"):
                raise
            validation_error = str(first_exc)
            original_exc: Exception = first_exc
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
        repair_request_hash = _payload_hash(repair_payload)
        bind_execution = getattr(self._provider, "bind_execution", None)
        if callable(bind_execution):
            bind_execution(
                context=repair_context,
                decision=repair_decision,
                canonical_request_sha256=repair_request_hash,
                cache_key=hashlib.sha256(
                    f"inline-json-repair-v1:{repair_request_hash}".encode()
                ).hexdigest(),
            )
        repaired = self._provider.generate_routed(
            repair_payload,
            response_model,
            timeout_seconds=repair_decision.timeout_seconds,
            max_retries=0,
        )
        if not isinstance(repaired, str) or not repaired.strip():
            raise EmptyCompletionError(
                "empty content rejected during JSON repair",
                meta=_meta_from_metrics(
                    self._provider.last_call_metrics,
                    request_hash=_payload_hash(repair_payload),
                    decision=repair_decision,
                    full_request_tokens=repair_tokens,
                ),
            )
        try:
            normalized = local_json_repair(repaired)
            parsed = response_model.model_validate_json(normalized)
        except (ValueError, json.JSONDecodeError) as repair_exc:
            # One final local salvage of the original payload before fail-closed.
            try:
                normalized = local_json_repair(content)
                parsed = response_model.model_validate_json(normalized)
            except (ValueError, json.JSONDecodeError):
                raise repair_exc from original_exc
        provenance = _provider_provenance(
            decision=repair_decision,
            prompt_version="inline-json-repair-v1",
            schema_version=schema_version,
            request_hash=repair_request_hash,
            response_content=normalized,
            metrics=self._provider.last_call_metrics,
            full_request_tokens=repair_tokens,
            soft_limit_exceeded=soft_exceeded,
        )
        return parsed, normalized, [provenance]

    def _write_cache(
        self,
        path: Path,
        content: str,
        parsed: BaseModel,
        provenance: list[ProviderProvenance],
    ) -> None:
        if not content.strip():
            return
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

    def _write_provider_failure(
        self,
        context: TaskContext,
        meta: EmptyCompletionMeta,
    ) -> None:
        root = self._settings.deepseek_routing_cache_dir.parent / "provider_failures"
        root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%f")
        path = root / f"{context.document_id or 'unknown'}_{context.task_type.value}_{stamp}.json"
        path.write_text(
            json.dumps(
                {
                    "document_id": context.document_id,
                    "task_type": context.task_type.value,
                    "empty_completion": sanitize_failure_record(meta),
                    "notes": [
                        "invalid empty completion; not written to success cache",
                        "reasoning_content never used as final JSON",
                    ],
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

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


def _meta_from_metrics(
    metrics: ProviderCallMetrics | None,
    *,
    request_hash: str,
    decision: RouteDecision,
    full_request_tokens: int,
) -> EmptyCompletionMeta:
    klass = EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE
    if metrics and metrics.empty_completion_class:
        try:
            klass = EmptyCompletionClass(metrics.empty_completion_class)
        except ValueError:
            klass = EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE
    return EmptyCompletionMeta(
        request_hash=request_hash,
        provider="deepseek",
        route_scenario=decision.task_type.value,
        resolved_model=decision.model_name,
        model_tier=decision.model_tier.value,
        thinking_enabled=decision.thinking_mode == ThinkingMode.ENABLED,
        thinking_level=decision.reasoning_effort,
        input_token_estimate=full_request_tokens,
        configured_max_output_tokens=decision.max_output_tokens,
        provider_prompt_tokens=metrics.prompt_tokens if metrics else None,
        provider_completion_tokens=metrics.completion_tokens if metrics else None,
        finish_reason=metrics.finish_reason if metrics else None,
        content_length=int(metrics.content_length or 0) if metrics else 0,
        reasoning_content_length=int(metrics.reasoning_content_length or 0) if metrics else 0,
        http_status=metrics.http_status if metrics else None,
        attempt_number=metrics.retry_count if metrics else 0,
        cache_hit=False,
        latency_seconds=metrics.latency_seconds if metrics else None,
        empty_completion_class=klass,
    )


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


def request_token_contract(
    decision: RouteDecision,
    payload: dict[str, Any],
    *,
    planning_fraction: float = 0.85,
) -> dict[str, int | bool]:
    """Return the exact token gate metadata used by planning and execution."""

    if decision.effective_input_limit is None:
        raise ValueError(f"Route {decision.task_type.value} has no effective model input limit.")
    if decision.model_context_window is None:
        raise ValueError(f"Route {decision.task_type.value} has no model context limit.")
    if not 0 < planning_fraction <= 1:
        raise ValueError("planning_fraction must be in (0, 1]")
    serialized_tokens = estimate_serialized_request_tokens(payload)
    planning_target = floor(decision.effective_input_limit * planning_fraction)
    return {
        "serialized_request_token_count": serialized_tokens,
        "model_context_limit": decision.model_context_window,
        "configured_max_output_tokens": decision.max_output_tokens,
        "effective_input_limit": decision.effective_input_limit,
        "planning_target_limit": planning_target,
        "headroom": decision.effective_input_limit - serialized_tokens,
        "within_effective_limit": (serialized_tokens <= decision.effective_input_limit),
        "within_planning_target": serialized_tokens <= planning_target,
    }


def validate_request_token_limits(
    decision: RouteDecision,
    payload: dict[str, Any],
) -> tuple[int, bool]:
    contract = request_token_contract(decision, payload)
    estimate = int(contract["serialized_request_token_count"])
    effective_limit = int(contract["effective_input_limit"])
    if not contract["within_effective_limit"]:
        raise ContextWindowExceeded(
            "Serialized request exceeds the routed model effective input limit: "
            f"{estimate} > {effective_limit}"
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
    """Best-effort local salvage for fence/truncated/trailing-comma JSON."""

    value = content.strip()
    if value.startswith("```"):
        lines = value.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        value = "\n".join(lines).strip()
    start_obj = value.find("{")
    start_arr = value.find("[")
    if start_obj < 0 and start_arr < 0:
        raise json.JSONDecodeError("No JSON object/array found", value, 0)
    if start_obj < 0 or (0 <= start_arr < start_obj):
        start = start_arr
        closer = "]"
    else:
        start = start_obj
        closer = "}"
    value = value[start:]
    end = value.rfind(closer)
    if end >= 0:
        candidate = value[: end + 1]
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        try:
            json.loads(candidate)
            return candidate
        except json.JSONDecodeError:
            value = candidate
    # Truncation salvage: close open strings/brackets.
    salvaged = _salvage_truncated_json(value)
    json.loads(salvaged)
    return salvaged


def _salvage_truncated_json(value: str) -> str:
    in_string = False
    escape = False
    stack: list[str] = []
    for char in value:
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
            continue
        if char in "{[":
            stack.append("}" if char == "{" else "]")
        elif char in "}]" and stack and stack[-1] == char:
            stack.pop()
    if in_string:
        value += '"'
    value = re.sub(r",\s*$", "", value.rstrip())
    # Drop a trailing incomplete key/value fragment after the last comma/colon.
    value = re.sub(r",\s*\"[^\"]*\"\s*:\s*(\"[^\"]*)?$", "", value)
    value = re.sub(r",\s*\"[^\"]*$", "", value)
    value = re.sub(r",\s*$", "", value)
    while stack:
        value += stack.pop()
    value = re.sub(r",\s*([}\]])", r"\1", value)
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


def canonical_request_payload_bytes(payload: Any) -> bytes:
    """Return the one canonical byte representation used for provider identity."""

    return json.dumps(
        payload,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")


def canonical_request_payload_hash(payload: Any) -> str:
    """Hash provider request bytes without whitespace or a trailing newline."""

    return hashlib.sha256(canonical_request_payload_bytes(payload)).hexdigest()


def _payload_hash(payload: dict[str, Any]) -> str:
    """Backward-compatible private alias for the public request hash contract."""

    return canonical_request_payload_hash(payload)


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
