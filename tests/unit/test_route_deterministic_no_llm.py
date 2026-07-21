from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_exact_cross_table_sample_match_uses_python(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.CROSS_TABLE_LINKING,
            has_cross_table_context=True,
            metadata={"deterministic_match_available": True},
        ),
        routing_policy,
    )
    assert decision.provider == "deterministic"
    assert decision.model_tier == ModelTier.NONE
    assert decision.model_name is None
