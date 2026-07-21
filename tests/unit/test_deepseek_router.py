from backend.llm.routing.models import (
    ModelTier,
    RoutingPolicy,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_language_does_not_change_simple_route(
    routing_policy: RoutingPolicy,
) -> None:
    chinese = resolve_route(
        TaskContext(task_type=TaskType.METADATA_EXTRACTION, language="zh"),
        routing_policy,
    )
    english = resolve_route(
        TaskContext(task_type=TaskType.METADATA_EXTRACTION, language="en"),
        routing_policy,
    )
    assert chinese.model_tier == english.model_tier == ModelTier.FLASH
    assert chinese.model_name == english.model_name


def test_moderate_task_routes_to_flash_thinking(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.SAMPLE_DEFINITION,
            complexity=TaskComplexity.MODERATE,
        ),
        routing_policy,
    )
    assert decision.model_tier == ModelTier.FLASH
    assert decision.thinking_mode == ThinkingMode.ENABLED
    assert decision.reasoning_effort == "high"
