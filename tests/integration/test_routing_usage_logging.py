import csv

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing.executor import RoutedExecutor, generate_routing_report
from backend.llm.routing.models import RoutingPolicy, TaskContext
from backend.llm.routing.task_types import TaskType


class _Output(BaseModel):
    value: str


def test_routing_usage_log_and_report_are_non_sensitive(
    routing_settings: Settings,
    routing_policy: RoutingPolicy,
) -> None:
    executor = RoutedExecutor(
        provider=MockLLMClient({"_Output": _Output(value="ok")}),
        policy=routing_policy,
        settings=routing_settings,
    )
    executor.execute(
        context=TaskContext(task_type=TaskType.METADATA_EXTRACTION),
        messages=[{"role": "user", "content": "SECRET_SOURCE_TEXT"}],
        response_model=_Output,
        prompt_version="p1",
        schema_version="s1",
    )
    content = routing_settings.deepseek_routing_usage_path.read_text(encoding="utf-8")
    assert "SECRET_SOURCE_TEXT" not in content
    with routing_settings.deepseek_routing_usage_path.open(encoding="utf-8", newline="") as stream:
        row = next(csv.DictReader(stream))
    assert row["model_name"] == "deepseek-v4-flash"
    report = generate_routing_report(
        routing_settings.deepseek_routing_usage_path,
        json_path=routing_settings.deepseek_routing_report_json_path,
        markdown_path=routing_settings.deepseek_routing_report_markdown_path,
    )
    assert report["flash_calls"] == 1
