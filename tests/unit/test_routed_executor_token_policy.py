"""Dynamic routed-model token limits and provenance."""

from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import ContextWindowExceeded, RoutedExecutor
from backend.llm.routing.models import TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class _Response(BaseModel):
    value: str


class _Provider:
    def __init__(self) -> None:
        self.calls = 0
        self.last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del response_model, timeout_seconds, max_retries
        self.calls += 1
        self.last_call_metrics = ProviderCallMetrics(
            model=str(payload["model"]),
            latency_seconds=0.01,
            retry_count=0,
            repair_count=0,
            input_character_count=1,
            output_character_count=13,
            success=True,
            prompt_tokens=777,
            completion_tokens=5,
        )
        return '{"value":"ok"}'


def _executor(tmp_path: Path, provider: _Provider) -> RoutedExecutor:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
    )
    return RoutedExecutor(
        provider=provider,
        policy=load_routing_policy(settings),
        settings=settings,
    )


def _execute(
    executor: RoutedExecutor,
    content: str,
    *,
    input_token_estimate: int,
    bypass_cache: bool = True,
):
    return executor.execute(
        context=TaskContext(
            task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
            document_id="TOKENS",
            input_token_estimate=input_token_estimate,
        ),
        messages=[
            {"role": "system", "content": "Use supplied context only."},
            {"role": "user", "content": content},
        ],
        response_model=_Response,
        prompt_version="token-policy-test-v1",
        schema_version="token-policy-schema-v1",
        bypass_cache=bypass_cache,
    )


def test_legacy_6004_source_estimate_no_longer_blocks(tmp_path: Path) -> None:
    provider = _Provider()
    result = _execute(
        _executor(tmp_path, provider),
        "x" * 18000,
        input_token_estimate=6004,
    )

    assert provider.calls == 1
    assert result.full_request_token_estimate > 6004


def test_soft_target_overrun_is_allowed_and_audited(tmp_path: Path) -> None:
    provider = _Provider()
    result = _execute(
        _executor(tmp_path, provider),
        "x" * 40000,
        input_token_estimate=13000,
    )

    assert provider.calls == 1
    assert result.soft_limit_exceeded is True
    assert result.overrun_reason == "semantic_unit_preserved"
    assert result.provider_provenance[0].provider == "deepseek"
    assert result.provider_provenance[0].input_tokens == 777


def test_dynamic_hard_limit_fails_before_provider(tmp_path: Path) -> None:
    provider = _Provider()

    with pytest.raises(ContextWindowExceeded):
        _execute(
            _executor(tmp_path, provider),
            "x" * 200000,
            input_token_estimate=65000,
        )

    assert provider.calls == 0


def test_missing_model_context_window_fails_closed(tmp_path: Path) -> None:
    config = tmp_path / "routing.yaml"
    text = (PROJECT_ROOT / "config/deepseek_routing.yaml").read_text(encoding="utf-8")
    config.write_text(
        text.replace("    context_window: 65536\n", "", 1),
        encoding="utf-8",
    )
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=config,
    )

    with pytest.raises(ValueError, match="context_window"):
        load_routing_policy(settings)


def test_cache_retains_original_provider_provenance(tmp_path: Path) -> None:
    provider = _Provider()
    executor = _executor(tmp_path, provider)

    first = _execute(
        executor,
        "stable request",
        input_token_estimate=10,
        bypass_cache=False,
    )
    second = _execute(
        executor,
        "stable request",
        input_token_estimate=10,
        bypass_cache=False,
    )

    assert provider.calls == 1
    assert first.provider_provenance[0].billable is True
    assert second.cache_hit is True
    assert second.provider_provenance[0].cache_hit is True
    assert second.provider_provenance[0].billable is False
    assert (
        second.provider_provenance[0].resolved_model_name
        == first.provider_provenance[0].resolved_model_name
    )
