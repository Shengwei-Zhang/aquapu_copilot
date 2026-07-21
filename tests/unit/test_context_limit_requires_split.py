from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_oversized_context_requires_structured_split(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.METADATA_EXTRACTION,
            input_token_estimate=16001,
        ),
        routing_policy,
    )
    assert decision.provider == "context_split_required"
    assert decision.model_tier == ModelTier.NONE
    assert decision.rationale_codes == ["context_too_large"]
