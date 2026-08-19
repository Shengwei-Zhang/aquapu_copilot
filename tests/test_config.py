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


def test_public_compose_api_token_name_maps_to_runtime_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AQUAPU_API_TOKEN", "deployment-service-token")

    settings = Settings(_env_file=None)

    assert settings.api_access_token == "deployment-service-token"


def test_api_access_token_can_still_be_set_by_field_name() -> None:
    settings = Settings(_env_file=None, api_access_token="direct-service-token")

    assert settings.api_access_token == "direct-service-token"
