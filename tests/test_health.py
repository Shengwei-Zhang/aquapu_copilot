"""FastAPI health endpoint tests."""

from fastapi.testclient import TestClient

from backend.api.dependencies import get_vector_store
from backend.core.config import get_settings
from backend.main import app


def test_health_endpoint() -> None:
    settings = get_settings()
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
        "embedding_dimension": get_vector_store().embedding_dimension,
        "public_demo": settings.public_demo,
    }


def test_readiness_endpoint_reports_persistent_search_state() -> None:
    settings = get_settings()
    with TestClient(app) as client:
        response = client.get("/api/v1/ready")

    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["database_ready"] is True
    assert payload["vector_store_ready"] is True
    assert payload["released_document_count"] >= 0
    assert payload["formal_vector_count"] >= 0
    assert payload["real_fulltext_chunk_count"] >= 0
    assert payload["write_access_protected"] is bool(
        settings.public_demo or settings.api_access_token
    )
    assert payload["errors"] == []
