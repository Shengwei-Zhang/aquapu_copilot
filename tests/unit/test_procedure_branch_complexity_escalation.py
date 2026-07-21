from backend.llm.routing.models import TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_procedure_branch_complexity_escalation(routing_policy) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
            has_cross_page_context=True,
            has_conflicting_values=True,
            metadata={"branch_count": 3},
        ),
        routing_policy,
    )
    assert decision.reasoning_effort == "max"
    assert decision.complexity_score == 6
    assert decision.escalated_from == "pro/high"
    assert decision.escalation_reason
