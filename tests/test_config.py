"""Configuration tests."""

import pytest

from backend.core.config import Settings


def test_default_provider_is_offline_mock() -> None:
    settings = Settings(_env_file=None)

    assert settings.llm_provider == "mock"
    assert settings.openai_api_key is None


def test_environment_values_are_validated(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_ENV", "test")
    monkeypatch.setenv("LLM_PROVIDER", "mock")

    settings = Settings(_env_file=None)

    assert settings.app_env == "test"
    assert settings.llm_provider == "mock"
