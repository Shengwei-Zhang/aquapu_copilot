from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_unprocessed_flowchart_requires_visual_preprocessing(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.PROCEDURE_EXTRACTION,
            requires_visual_input=True,
        ),
        routing_policy,
    )
    assert decision.provider == "vision_preprocessing_required"
    assert decision.model_tier == ModelTier.NONE
