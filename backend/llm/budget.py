"""Fail-closed provider budget enforcement for one document run."""

from typing import Any

from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics, T
from backend.llm.routing.executor import (
    RoutedTextProvider,
    estimate_serialized_request_tokens,
)


class ProviderBudgetExceeded(RuntimeError):
    """Raised before another provider attempt can exceed a hard limit."""


class BudgetedRoutedProvider:
    """Cap calls and tokens around the existing routed provider."""

    def __init__(
        self,
        provider: RoutedTextProvider,
        budget: RealAPIBudget,
    ) -> None:
        self._provider = provider
        self.budget = budget
        self.billable_calls = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        remaining_calls = self.budget.max_billable_calls - self.billable_calls
        if remaining_calls <= 0:
            raise ProviderBudgetExceeded("max_billable_calls exceeded")
        estimated_input = estimate_serialized_request_tokens(payload)
        if self.input_tokens + estimated_input > self.budget.max_input_tokens:
            raise ProviderBudgetExceeded("max_input_tokens exceeded")
        remaining_output = self.budget.max_output_tokens - self.output_tokens
        if remaining_output <= 0:
            raise ProviderBudgetExceeded("max_output_tokens exceeded")
        bounded_payload = dict(payload)
        bounded_payload["max_tokens"] = min(
            int(payload.get("max_tokens") or remaining_output),
            remaining_output,
        )
        try:
            content = self._provider.generate_routed(
                bounded_payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=min(max_retries, remaining_calls - 1),
            )
        except Exception:
            self._record_attempt(estimated_input=estimated_input, content=None)
            raise
        self._record_attempt(estimated_input=estimated_input, content=content)
        if self.billable_calls > self.budget.max_billable_calls:
            raise ProviderBudgetExceeded("max_billable_calls exceeded")
        if self.input_tokens > self.budget.max_input_tokens:
            raise ProviderBudgetExceeded("max_input_tokens exceeded")
        if self.output_tokens > self.budget.max_output_tokens:
            raise ProviderBudgetExceeded("max_output_tokens exceeded")
        return content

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

    def snapshot(self) -> dict[str, int]:
        return {
            "billable_calls": self.billable_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }
