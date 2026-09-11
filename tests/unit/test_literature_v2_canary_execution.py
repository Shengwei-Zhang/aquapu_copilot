from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.domain.literature_v2 import ProfileFieldResolution
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.canary_batch_execution import CanaryRouter, _frozen_gate
from backend.services.literature.provider_raw_capture import RawCapturingRoutedProvider


class _Response(BaseModel):
    value: str


class _Provider:
    def __init__(self) -> None:
        self.last_call_metrics: ProviderCallMetrics | None = None
        self.calls = 0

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
        self.last_call_metrics = ProviderCallMetrics(
            model="deepseek-chat",
            latency_seconds=0.01,
            retry_count=0,
            repair_count=0,
            input_character_count=10,
            output_character_count=10,
            success=True,
            prompt_tokens=10,
            completion_tokens=5,
            finish_reason="stop",
        )
        return '{"value":"ok"}'


class _BindingProvider(_Provider):
    def __init__(self) -> None:
        super().__init__()
        self.binding: dict[str, Any] | None = None
        self.payload: dict[str, Any] | None = None

    def bind_execution(self, **kwargs: Any) -> None:
        self.binding = kwargs

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        self.payload = dict(payload)
        return super().generate_routed(
            payload,
            response_model,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )


def _settings(tmp_path: Path) -> Settings:
    root = Path(__file__).resolve().parents[2]
    return Settings(
        project_root=root,
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "routing.csv",
    )


@pytest.mark.parametrize(
    ("task_type", "expected"),
    [
        (TaskType.LITERATURE_DOCUMENT_PROFILE, ("flash", "disabled", None)),
        (
            TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX,
            ("pro", "disabled", None),
        ),
        (
            TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION,
            ("pro", "enabled", "medium"),
        ),
    ],
)
def test_canary_router_never_uses_high(
    tmp_path: Path,
    task_type: TaskType,
    expected: tuple[str, str, str | None],
) -> None:
    settings = _settings(tmp_path)
    decision = CanaryRouter(load_routing_policy(settings)).route(
        TaskContext(
            task_type=task_type,
            document_id="LIT-TEST",
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.HIGH,
            has_ambiguous_fields=True,
            has_cross_table_context=True,
        )
    )
    assert (
        decision.model_tier.value,
        decision.thinking_mode.value,
        decision.reasoning_effort,
    ) == expected
    assert decision.max_concurrency == 1
    assert decision.allow_model_fallback is False


def test_document_budget_separates_semantic_and_transport_caps() -> None:
    snapshots: list[dict[str, int]] = []
    provider = _Provider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=3,
            max_input_tokens=100,
            max_output_tokens=100,
        ),
        max_semantic_calls=1,
        on_snapshot=lambda payload: snapshots.append(payload),
    )
    assert (
        budgeted.generate_routed({}, _Response, timeout_seconds=1, max_retries=0)
        == '{"value":"ok"}'
    )
    with pytest.raises(ProviderBudgetExceeded, match="max_semantic_calls"):
        budgeted.generate_routed({}, _Response, timeout_seconds=1, max_retries=0)
    assert snapshots[-1]["semantic_calls"] == 1
    assert snapshots[-1]["transport_retry_attempts"] == 0


def test_budget_forwards_raw_capture_binding_and_preserves_frozen_output() -> None:
    provider = _BindingProvider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1000,
            max_output_tokens=6000,
        ),
        preserve_max_output_tokens=True,
    )
    budgeted.bind_execution(canonical_request_sha256="frozen-request")
    budgeted.generate_routed(
        {"model": "deepseek-chat", "messages": [], "max_tokens": 6000},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    assert provider.binding == {"canonical_request_sha256": "frozen-request"}
    assert provider.payload is not None
    assert provider.payload["max_tokens"] == 6000


def test_frozen_output_limit_fails_closed_instead_of_mutating_request() -> None:
    provider = _BindingProvider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1000,
            max_output_tokens=5999,
        ),
        preserve_max_output_tokens=True,
    )
    with pytest.raises(ProviderBudgetExceeded, match="preserve frozen max_tokens"):
        budgeted.generate_routed(
            {"model": "deepseek-chat", "messages": [], "max_tokens": 6000},
            _Response,
            timeout_seconds=1,
            max_retries=0,
        )
    assert provider.calls == 0


def test_disabled_cumulative_budget_preserves_request_and_still_tracks_usage() -> None:
    provider = _BindingProvider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1,
            max_output_tokens=1,
        ),
        enforce_cumulative_budget=False,
        preserve_max_output_tokens=True,
        initial_usage={
            "billable_calls": 1,
            "input_tokens": 10,
            "output_tokens": 5,
        },
    )
    payload = {"model": "deepseek-chat", "messages": [], "max_tokens": 6000}

    budgeted.generate_routed(
        payload,
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    budgeted.generate_routed(
        payload,
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )

    assert provider.calls == 2
    assert provider.payload == payload
    assert budgeted.snapshot() == {
        "billable_calls": 3,
        "input_tokens": 30,
        "output_tokens": 15,
        "semantic_calls": 2,
        "transport_retry_attempts": 0,
    }


def test_disabled_cumulative_budget_keeps_semantic_call_limit() -> None:
    provider = _Provider()
    budgeted = BudgetedRoutedProvider(
        provider,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1,
            max_output_tokens=1,
        ),
        enforce_cumulative_budget=False,
        max_semantic_calls=1,
    )

    budgeted.generate_routed({}, _Response, timeout_seconds=1, max_retries=0)

    with pytest.raises(ProviderBudgetExceeded, match="max_semantic_calls"):
        budgeted.generate_routed({}, _Response, timeout_seconds=1, max_retries=0)


def test_executor_auto_binds_raw_capture_before_validation(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    provider = _Provider()
    raw = RawCapturingRoutedProvider(provider, capture_root=tmp_path / "raw")
    policy = load_routing_policy(settings)
    executor = RoutedExecutor(
        provider=raw,
        policy=policy,
        settings=settings,
        router=CanaryRouter(policy),
    )
    result = executor.execute(
        context=TaskContext(
            task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
            document_id="LIT-TEST",
        ),
        messages=[{"role": "user", "content": "return ok"}],
        response_model=_Response,
        prompt_version="test-prompt-v1",
        schema_version="test-schema-v1",
    )
    assert result.parsed_result == _Response(value="ok")
    captures = list((tmp_path / "raw").rglob("*.json"))
    assert len(captures) == 1
    payload = json.loads(captures[0].read_text(encoding="utf-8"))
    assert payload["raw_final_content"] == '{"value":"ok"}'
    assert payload["reasoning_content_used_as_answer"] is False


@pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/canary_batch_execution_plan.json"
)
def test_frozen_canary_files_match_approved_hashes() -> None:
    root = Path(__file__).resolve().parents[2]
    frozen = _frozen_gate(root)
    assert frozen["budget_proposal"].startswith("7626e15a")
    assert frozen["stability_proof"].endswith("aa891")


def test_empty_profile_list_without_evidence_becomes_unresolved() -> None:
    field = ProfileFieldResolution(
        value=[],
        unresolved=False,
        evidence_ids=[],
        reason="No ambiguous headings found.",
    )
    assert field.value is None
    assert field.unresolved is True
