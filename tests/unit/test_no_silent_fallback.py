import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    value: str


class _FailingProvider:
    last_call_metrics: ProviderCallMetrics | None = None
    calls = 0

    def generate_routed(self, *args: object, **kwargs: object) -> str:
        self.calls += 1
        raise RuntimeError("provider failed")


def test_provider_failure_does_not_silently_fallback(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    provider = _FailingProvider()
    executor = RoutedExecutor(
        provider=provider,
        policy=routing_policy,
        settings=routing_settings,
    )
    with pytest.raises(RuntimeError, match="provider failed"):
        executor.execute(
            context=TaskContext(task_type=TaskType.METADATA_EXTRACTION),
            messages=[{"role": "user", "content": "x"}],
            response_model=_Output,
            prompt_version="p1",
            schema_version="s1",
        )
    assert provider.calls == 1
