from backend.llm.routing.executor import build_provider_request
from backend.llm.routing.models import RiskLevel, RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_thinking_payload_contains_enabled_and_effort(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(
            task_type=TaskType.EVIDENCE_AUDIT,
            risk_level=RiskLevel.HIGH,
        ),
        routing_policy,
    )
    payload = build_provider_request(decision, [{"role": "user", "content": "x"}])
    assert payload["thinking"] == {"type": "enabled"}
    assert payload["reasoning_effort"] == "high"
