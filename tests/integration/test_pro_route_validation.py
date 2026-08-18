from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    links: list[str]


class _CapturingProvider:
    last_call_metrics = ProviderCallMetrics(
        model="deepseek-v4-pro",
        latency_seconds=0.01,
        retry_count=0,
        repair_count=0,
        input_character_count=1,
        output_character_count=13,
        success=True,
    )

    def __init__(self) -> None:
        self.payload: dict[str, Any] = {}

    def generate_routed(
        self,
        payload: dict[str, Any],
        *args: object,
        **kwargs: object,
    ) -> str:
        self.payload = payload
        return '{"links":[]}'


def test_cross_table_route_uses_pro_high_and_validates(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    provider = _CapturingProvider()
    executor = RoutedExecutor(
        provider=provider,
        policy=routing_policy,
        settings=routing_settings,
    )
    result = executor.execute(
        context=TaskContext(
            task_type=TaskType.CROSS_TABLE_LINKING,
            has_cross_table_context=True,
            table_count=2,
        ),
        messages=[{"role": "user", "content": "two bounded tables"}],
        response_model=_Output,
        prompt_version="p1",
        schema_version="s1",
    )
    assert provider.payload["model"] == "deepseek-v4-pro"
    assert provider.payload["reasoning_effort"] == "high"
    user_message = provider.payload["messages"][-1]
    assert user_message["role"] == "user"
    assert '"links"' in user_message["content"]
    assert "JSON schema" in user_message["content"]
    assert result.parsed_result == _Output(links=[])
