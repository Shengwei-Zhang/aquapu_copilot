from backend.llm.routing.executor import build_provider_request
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.router import resolve_route
from backend.llm.routing.task_types import TaskType


def test_thinking_payload_has_no_sampling_parameters(
    routing_policy: RoutingPolicy,
) -> None:
    decision = resolve_route(
        TaskContext(task_type=TaskType.PROCEDURE_EXTRACTION),
        routing_policy,
    )
    payload = build_provider_request(decision, [{"role": "user", "content": "x"}])
    prohibited = {"temperature", "top_p", "presence_penalty", "frequency_penalty"}
    assert prohibited.isdisjoint(payload)
