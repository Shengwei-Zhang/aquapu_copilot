from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    value: str


def test_routed_executor_validates_mock_response(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    provider = MockLLMClient({"_Output": _Output(value="ok")})
    executor = RoutedExecutor(
        provider=provider,
        policy=routing_policy,
        settings=routing_settings,
    )
    result = executor.execute(
        context=TaskContext(task_type=TaskType.METADATA_EXTRACTION),
        messages=[{"role": "user", "content": "bounded metadata"}],
        response_model=_Output,
        prompt_version="p1",
        schema_version="s1",
    )
    assert result.parsed_result == _Output(value="ok")
    assert result.validation_status == "validated"
