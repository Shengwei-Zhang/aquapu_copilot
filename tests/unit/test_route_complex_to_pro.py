from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext, ThinkingMode
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_cross_table_series_definition_routes_to_pro_high(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.EXPERIMENT_SERIES_DEFINITION,
            has_cross_table_context=True,
            table_count=2,
        ),
        routing_policy,
    )
    assert decision.model_tier == ModelTier.PRO
    assert decision.thinking_mode == ThinkingMode.ENABLED
    assert decision.reasoning_effort == "high"
