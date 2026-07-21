from backend.llm.routing.executor import build_route_cache_key
from backend.llm.routing.models import ThinkingMode
from backend.llm.routing.task_types import TaskType


def test_cache_key_distinguishes_model_and_thinking_mode() -> None:
    base = {
        "task_type": TaskType.EVIDENCE_AUDIT,
        "document_id": "DOC",
        "input_content_hash": "abc",
        "prompt_version": "p1",
        "schema_version": "s1",
        "routing_policy_version": "r1",
    }
    flash = build_route_cache_key(
        **base,
        model_name="deepseek-v4-flash",
        thinking_mode=ThinkingMode.DISABLED,
        reasoning_effort=None,
    )
    pro = build_route_cache_key(
        **base,
        model_name="deepseek-v4-pro",
        thinking_mode=ThinkingMode.ENABLED,
        reasoning_effort="high",
    )
    assert flash != pro
