"""FastAPI health endpoint tests."""

from fastapi.testclient import TestClient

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
        "embedding_provider": settings.embedding_provider,
        "public_demo": settings.public_demo,
    }
