from backend.llm.routing.executor import build_provider_request
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_non_thinking_payload_disables_thinking(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(task_type=TaskType.DOCUMENT_CLASSIFICATION),
        routing_policy,
    )
    payload = build_provider_request(decision, [{"role": "user", "content": "x"}])
    assert payload["thinking"] == {"type": "disabled"}
    assert "reasoning_effort" not in payload
    assert payload["response_format"] == {"type": "json_object"}
