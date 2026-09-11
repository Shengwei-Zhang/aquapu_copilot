"""Fail-closed provider budget enforcement for one document run."""

import threading
from collections.abc import Callable
from typing import Any

from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics, T
from backend.llm.routing.executor import (
    RoutedTextProvider,
    estimate_serialized_request_tokens,
)


class ProviderBudgetExceeded(RuntimeError):
    """Raised before another provider attempt can exceed a hard limit."""


class BudgetedRoutedProvider:
    """Track routed usage and optionally enforce cumulative run ceilings."""

    def __init__(
        self,
        provider: RoutedTextProvider,
        budget: RealAPIBudget,
        *,
        enforce_cumulative_budget: bool = True,
        max_semantic_calls: int | None = None,
        max_transport_retry_attempts: int | None = None,
        preserve_max_output_tokens: bool = False,
        initial_usage: dict[str, int] | None = None,
        on_snapshot: Callable[[dict[str, int]], None] | None = None,
    ) -> None:
        self._provider = provider
        self.budget = budget
        self.enforce_cumulative_budget = enforce_cumulative_budget
        usage = initial_usage or {}
        self.billable_calls = int(usage.get("billable_calls", 0))
        self.input_tokens = int(usage.get("input_tokens", 0))
        self.output_tokens = int(usage.get("output_tokens", 0))
        self.semantic_calls = int(usage.get("semantic_calls", 0))
        self.transport_retry_attempts = int(usage.get("transport_retry_attempts", 0))
        self.max_semantic_calls = max_semantic_calls
        self.max_transport_retry_attempts = max_transport_retry_attempts
        self.preserve_max_output_tokens = preserve_max_output_tokens
        self._on_snapshot = on_snapshot
        self._lock = threading.RLock()
        self._thread_state = threading.local()
        self._reserved_calls = 0
        self._reserved_input_tokens = 0
        self._reserved_output_tokens = 0
        self._reserved_transport_attempts = 0
        self.last_call_metrics: ProviderCallMetrics | None = None

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        return getattr(self._thread_state, "last_call_metrics", None)

    @last_call_metrics.setter
    def last_call_metrics(self, value: ProviderCallMetrics | None) -> None:
        self._thread_state.last_call_metrics = value

    def bind_execution(self, **kwargs: Any) -> None:
        """Forward raw-capture binding without changing request identity."""

        bind = getattr(self._provider, "bind_execution", None)
        if callable(bind):
            bind(**kwargs)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        estimated_input = estimate_serialized_request_tokens(payload)
        reserved_calls = 0
        reserved_output = 0
        with self._lock:
            if self.max_semantic_calls is not None and (
                self.semantic_calls >= self.max_semantic_calls
            ):
                raise ProviderBudgetExceeded("max_semantic_calls exceeded")
            bounded_payload = dict(payload)
            remaining_calls: int | None = None
            if self.enforce_cumulative_budget:
                remaining_calls = (
                    self.budget.max_billable_calls
                    - self.billable_calls
                    - self._reserved_calls
                )
                if remaining_calls <= 0:
                    raise ProviderBudgetExceeded("max_billable_calls exceeded")
                if (
                    self.input_tokens
                    + self._reserved_input_tokens
                    + estimated_input
                    > self.budget.max_input_tokens
                ):
                    raise ProviderBudgetExceeded("max_input_tokens exceeded")
                remaining_output = (
                    self.budget.max_output_tokens
                    - self.output_tokens
                    - self._reserved_output_tokens
                )
                if remaining_output <= 0:
                    raise ProviderBudgetExceeded("max_output_tokens exceeded")
                requested_output = int(payload.get("max_tokens") or remaining_output)
                if self.preserve_max_output_tokens and requested_output > remaining_output:
                    raise ProviderBudgetExceeded(
                        "remaining output budget cannot preserve frozen max_tokens"
                    )
                bounded_payload["max_tokens"] = (
                    requested_output
                    if self.preserve_max_output_tokens
                    else min(requested_output, remaining_output)
                )
            else:
                # Cumulative accounting remains active, but the wrapper does
                # not rewrite or synthesize a per-request max_tokens value.
                # The routed request therefore retains its frozen provider,
                # context-window, and single-response limits.
                requested_output = int(payload.get("max_tokens") or 0)
            remaining_transport = (
                max_retries
                if self.max_transport_retry_attempts is None
                else max(
                    0,
                    self.max_transport_retry_attempts
                    - self.transport_retry_attempts
                    - self._reserved_transport_attempts,
                )
            )
            effective_retries = min(max_retries, remaining_transport)
            if remaining_calls is not None:
                effective_retries = min(effective_retries, remaining_calls - 1)
            # Reserve the complete possible attempt envelope before releasing the
            # lock.  This keeps concurrent requests from jointly crossing the
            # hard call/input/output gates.
            reserved_calls = 1 + effective_retries
            reserved_output = requested_output
            self._reserved_calls += reserved_calls
            self._reserved_input_tokens += estimated_input
            self._reserved_output_tokens += reserved_output
            self._reserved_transport_attempts += effective_retries
            self.semantic_calls += 1
        try:
            content = self._provider.generate_routed(
                bounded_payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=effective_retries,
            )
        except NonBillableProviderPreflightError:
            # The request never crossed the provider boundary.  Preserve both the
            # monetary ledger and semantic-attempt count.
            with self._lock:
                self.semantic_calls -= 1
                self._release_reservation(
                    calls=reserved_calls,
                    estimated_input=estimated_input,
                    requested_output=reserved_output,
                    transport_attempts=effective_retries,
                )
            raise
        except Exception:
            with self._lock:
                self._release_reservation(
                    calls=reserved_calls,
                    estimated_input=estimated_input,
                    requested_output=reserved_output,
                    transport_attempts=effective_retries,
                )
                self._record_attempt(estimated_input=estimated_input, content=None)
            raise
        with self._lock:
            self._release_reservation(
                calls=reserved_calls,
                estimated_input=estimated_input,
                requested_output=reserved_output,
                transport_attempts=effective_retries,
            )
            self._record_attempt(estimated_input=estimated_input, content=content)
            if self.enforce_cumulative_budget:
                if self.billable_calls > self.budget.max_billable_calls:
                    raise ProviderBudgetExceeded("max_billable_calls exceeded")
                if self.input_tokens > self.budget.max_input_tokens:
                    raise ProviderBudgetExceeded("max_input_tokens exceeded")
                if self.output_tokens > self.budget.max_output_tokens:
                    raise ProviderBudgetExceeded("max_output_tokens exceeded")
        return content

    def _release_reservation(
        self,
        *,
        calls: int,
        estimated_input: int,
        requested_output: int,
        transport_attempts: int,
    ) -> None:
        self._reserved_calls -= calls
        self._reserved_input_tokens -= estimated_input
        self._reserved_output_tokens -= requested_output
        self._reserved_transport_attempts -= transport_attempts

    def _record_attempt(
        self,
        *,
        estimated_input: int,
        content: str | None,
    ) -> None:
        metrics = self._provider.last_call_metrics
        self.last_call_metrics = metrics
        attempts = 1 + (metrics.retry_count if metrics else 0)
        self.billable_calls += attempts
        self.transport_retry_attempts += max(0, attempts - 1)
        self.input_tokens += (
            metrics.prompt_tokens
            if metrics and metrics.prompt_tokens is not None
            else estimated_input
        )
        self.output_tokens += (
            metrics.completion_tokens
            if metrics and metrics.completion_tokens is not None
            else (max(1, len(content) // 4) if content else 0)
        )
        if self._on_snapshot is not None:
            self._on_snapshot(self.snapshot())

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "billable_calls": self.billable_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "semantic_calls": self.semantic_calls,
                "transport_retry_attempts": self.transport_retry_attempts,
            }
