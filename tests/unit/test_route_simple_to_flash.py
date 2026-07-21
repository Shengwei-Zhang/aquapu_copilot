from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext, ThinkingMode
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_simple_metadata_routes_to_flash_non_thinking(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(task_type=TaskType.METADATA_EXTRACTION),
        routing_policy,
    )
    assert decision.model_tier == ModelTier.FLASH
    assert decision.thinking_mode == ThinkingMode.DISABLED
    assert decision.model_name == "deepseek-v4-flash"
