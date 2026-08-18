"""External-service dependency wiring tests."""

from pathlib import Path

import pytest
from fastapi import HTTPException

from backend.api import dependencies
from backend.core.config import Settings
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.llm.mock_client import MockLLMClient


def test_embedding_provider_is_independent_of_generation_provider(
    monkeypatch,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="mock",
        embedding_provider="local",
        project_root=tmp_path,
    )
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)
    dependencies.get_embedding_client.cache_clear()

    client = dependencies.get_embedding_client()

    assert isinstance(client, LocalEmbeddingClient)
    assert isinstance(dependencies.create_llm_client(settings), MockLLMClient)
    dependencies.get_embedding_client.cache_clear()


def test_production_writes_require_bearer_token(monkeypatch, tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        api_access_token="private-token",
        project_root=tmp_path,
    )
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)

    with pytest.raises(HTTPException) as missing:
        dependencies.ensure_writes_allowed(None)
    assert missing.value.status_code == 401

    dependencies.ensure_writes_allowed("Bearer private-token")


def test_unprotected_production_writes_fail_closed(monkeypatch, tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        app_env="production",
        api_access_token=None,
        public_demo=False,
        project_root=tmp_path,
    )
    monkeypatch.setattr(dependencies, "get_settings", lambda: settings)

    with pytest.raises(HTTPException) as missing:
        dependencies.ensure_writes_allowed(None)
    assert missing.value.status_code == 503
