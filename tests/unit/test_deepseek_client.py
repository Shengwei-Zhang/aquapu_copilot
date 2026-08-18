"""DeepSeek provider behavior without network access."""

import json
import time
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.core.exceptions import ProviderRequestError
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient


class Result(BaseModel):
    answer: str


def test_deepseek_generates_and_validates_structured_json() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-key"
        payload = json.loads(request.content)
        content = '{"answer":"grounded"}' if "response_format" in payload else "grounded"
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": content}}]},
        )

    settings = Settings(
        _env_file=None,
        llm_provider="deepseek",
        llm_model="test-model",
        deepseek_api_key="test-key",
    )
    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    client = DeepSeekClient(settings, MockLLMClient(), http_client=http_client)

    assert client.generate_text("system", "question") == "grounded"
    assert client.generate_structured("system", "question", Result).answer == "grounded"
    assert len(client.embed(["polyurethane"])) == 1


@pytest.mark.parametrize("status_code", [429, 500, 503])
def test_deepseek_retries_transient_statuses(
    status_code: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0
    sleeps = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(status_code, json={"error": "temporary"})
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    monkeypatch.setattr(
        "backend.llm.deepseek_client.time.sleep",
        sleeps.append,
    )
    settings = Settings(
        _env_file=None,
        llm_provider="deepseek",
        llm_model="test-model",
        deepseek_api_key="test-key",
        deepseek_max_retries=1,
        deepseek_backoff_seconds=0.5,
    )
    client = DeepSeekClient(
        settings,
        MockLLMClient(),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    assert client.generate_text("system", "question") == "ok"
    assert calls == 2
    assert sleeps == [2.0]


def test_routed_request_has_hard_wall_clock_deadline() -> None:
    class HangingClient:
        def post(self, *_args: object, **_kwargs: object) -> Any:
            time.sleep(1)
            raise AssertionError("wall-clock deadline did not interrupt hanging read")

    settings = Settings(
        _env_file=None,
        llm_provider="deepseek",
        llm_model="test-model",
        deepseek_api_key="test-key",
    )
    client = DeepSeekClient(
        settings,
        MockLLMClient(),
        http_client=HangingClient(),  # type: ignore[arg-type]
    )
    started = time.monotonic()
    with pytest.raises(ProviderRequestError, match="hard wall-clock deadline"):
        client.generate_routed(
            {
                "model": "test-model",
                "messages": [{"role": "user", "content": "bounded"}],
            },
            Result,
            timeout_seconds=0.05,
            max_retries=0,
        )
    assert time.monotonic() - started < 0.5
