from backend.llm.routing.models import ModelTier, RiskLevel, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_procedure_branch_reconstruction_routes_to_pro_max(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
            risk_level=RiskLevel.CRITICAL,
        ),
        routing_policy,
    )
    assert decision.model_tier == ModelTier.PRO
    assert decision.reasoning_effort == "max"
    assert decision.max_output_tokens == 24576
