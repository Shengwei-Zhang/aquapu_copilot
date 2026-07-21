import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    value: str


class _ApiFailureProvider:
    last_call_metrics = ProviderCallMetrics(
        model="deepseek-v4-flash",
        latency_seconds=0.01,
        retry_count=2,
        repair_count=0,
        input_character_count=1,
        output_character_count=0,
        success=False,
        error_type="ConnectTimeout",
    )

    def generate_routed(self, *args: object, **kwargs: object) -> str:
        raise TimeoutError("real provider unavailable")


def test_api_failure_is_not_replaced_or_cached_as_success(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    executor = RoutedExecutor(
        provider=_ApiFailureProvider(),
        policy=routing_policy,
        settings=routing_settings,
    )
    with pytest.raises(TimeoutError):
        executor.execute(
            context=TaskContext(task_type=TaskType.METADATA_EXTRACTION),
            messages=[{"role": "user", "content": "x"}],
            response_model=_Output,
            prompt_version="p1",
            schema_version="s1",
        )
    assert not list(routing_settings.deepseek_routing_cache_dir.glob("*.json"))
