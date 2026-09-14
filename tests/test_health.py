"""FastAPI health endpoint tests."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import health as health_router
from backend.api.dependencies import get_vector_store
from backend.core.config import get_settings
from backend.main import app


def test_liveness_endpoint_does_not_initialize_dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_if_called() -> None:
        raise AssertionError("liveness must not initialize the vector store")

    monkeypatch.setattr(health_router, "get_vector_store", fail_if_called)
    with TestClient(app) as client:
        response = client.get("/api/v1/live")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "aquapu-copilot-backend",
    }


def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called() -> None:
        raise AssertionError("health must not initialize the vector store")

    settings = get_settings()
    get_vector_store.cache_clear()
    monkeypatch.setattr(health_router, "get_vector_store", fail_if_called)
    with TestClient(app) as client:
        response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "service": "aquapu-copilot-backend",
        "environment": settings.app_env,
        "llm_provider": settings.llm_provider,
        "generation_ready": True,
        "real_api_enabled": settings.aquapu_allow_real_api,
        "embedding_provider": settings.embedding_provider,
        "embedding_dimension": 384 if settings.embedding_provider == "local" else 1024,
        "public_demo": settings.public_demo,
    }
    assert get_vector_store.cache_info().currsize == 0


def test_readiness_endpoint_reports_persistent_search_state() -> None:
    settings = get_settings()
    with TestClient(app) as client:
        response = client.get("/api/v1/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["database_ready"] is True
    assert payload["vector_store_ready"] is True
    assert payload["storage_write_ready"] is True
    assert payload["released_document_count"] >= 0
    assert payload["formal_vector_count"] >= 0
    assert payload["real_fulltext_chunk_count"] >= 0
    assert payload["write_access_protected"] is bool(
        settings.public_demo or settings.api_access_token
    )
    assert payload["errors"] == []


def test_storage_readiness_checks_the_nearest_existing_parent(
    tmp_path: Path,
) -> None:
    target = tmp_path / "not-created" / "nested"

    assert health_router._directory_or_parent_is_writable(target) is True


def test_storage_readiness_rejects_a_non_writable_mount(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(health_router.os, "access", lambda *_args: False)

    assert health_router._directory_or_parent_is_writable(tmp_path / "data") is False


def test_sqlite_readiness_requires_database_and_parent_write_access(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    database = tmp_path / "aquapu.db"
    database.write_bytes(b"sqlite")
    monkeypatch.setattr(
        health_router.os,
        "access",
        lambda path, _mode: Path(path) != database,
    )

    assert health_router._sqlite_file_or_parent_is_writable(database) is False
