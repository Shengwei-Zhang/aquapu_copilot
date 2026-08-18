from backend.llm.routing.models import ModelTier, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_router_defers_complete_request_limit_to_executor(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.METADATA_EXTRACTION,
            input_token_estimate=16001,
        ),
        routing_policy,
    )
    assert decision.provider == "deepseek"
    assert decision.model_tier == ModelTier.FLASH
    assert decision.effective_input_limit
    assert decision.effective_input_limit > 16001
