"""DeepSeek structured output repair behavior."""

import httpx
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient


class RepairResult(BaseModel):
    answer: str


def test_invalid_json_is_repaired_once() -> None:
    calls = 0

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        content = '{"wrong":1}' if calls == 1 else '{"answer":"fixed"}'
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    settings = Settings(
        _env_file=None,
        llm_provider="deepseek",
        llm_model="test-model",
        deepseek_api_key="test-key",
        deepseek_max_retries=0,
        deepseek_repair_retries=1,
    )
    client = DeepSeekClient(
        settings,
        MockLLMClient(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    result = client.generate_structured("system", "question", RepairResult)
    assert result.answer == "fixed"
    assert calls == 2
    assert client.last_call_metrics
    assert client.last_call_metrics.repair_count == 1
