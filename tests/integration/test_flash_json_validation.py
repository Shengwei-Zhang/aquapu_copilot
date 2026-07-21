from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.base import ProviderCallMetrics
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    value: str


class _TrailingCommaProvider:
    last_call_metrics = ProviderCallMetrics(
        model="deepseek-v4-flash",
        latency_seconds=0.01,
        retry_count=0,
        repair_count=0,
        input_character_count=1,
        output_character_count=16,
        success=True,
    )

    def generate_routed(self, *args: object, **kwargs: object) -> str:
        return '{"value": "ok",}'


def test_flash_json_is_locally_repaired_and_validated(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    executor = RoutedExecutor(
        provider=_TrailingCommaProvider(),
        policy=routing_policy,
        settings=routing_settings,
    )
    result = executor.execute(
        context=TaskContext(task_type=TaskType.METADATA_EXTRACTION),
        messages=[{"role": "user", "content": "x"}],
        response_model=_Output,
        prompt_version="p1",
        schema_version="s1",
    )
    assert result.parsed_result == _Output(value="ok")
