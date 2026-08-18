from backend.llm.routing.models import TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_procedure_branch_default_pro_high(routing_policy) -> None:
    decision = resolve_route(
        TaskContext(task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION),
        routing_policy,
    )
    assert decision.reasoning_effort == "high"
    assert decision.max_output_tokens == 8192
    assert decision.complexity_score == 0
    assert decision.routing_policy_version == "ds-routing-v1.4"
