from backend.llm.routing.models import RiskLevel, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_routing_policy_v12(routing_policy) -> None:
    default = resolve_route(
        TaskContext(task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION),
        routing_policy,
    )
    critical = resolve_route(
        TaskContext(
            task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
            risk_level=RiskLevel.CRITICAL,
        ),
        routing_policy,
    )
    assert routing_policy.version == "ds-routing-v1.3"
    assert default.reasoning_effort == "high"
    assert critical.reasoning_effort == "max"
