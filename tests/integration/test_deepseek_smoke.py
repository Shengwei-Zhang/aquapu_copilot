"""Opt-in real DeepSeek connectivity smoke test."""

import os

import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.deepseek_client import DeepSeekClient
from backend.llm.mock_client import MockLLMClient


class SmokeResult(BaseModel):
    status: str


@pytest.mark.deepseek_smoke
def test_real_deepseek_structured_smoke() -> None:
    if os.getenv("RUN_DEEPSEEK_SMOKE") != "1":
        pytest.skip("Set RUN_DEEPSEEK_SMOKE=1 to call the real API")
    settings = Settings()
    if not settings.deepseek_api_key:
        pytest.skip("DEEPSEEK_API_KEY is not configured")
    result = DeepSeekClient(settings, MockLLMClient()).generate_structured(
        "Return only validated JSON.",
        "Set status to ok.",
        SmokeResult,
    )
    assert result.status == "ok"
