import pytest
from fastapi.testclient import TestClient

from backend.main import app

pytestmark = pytest.mark.pilot_assets


def test_release_candidate_readonly_api_contracts() -> None:
    client = TestClient(app)
    for path in (
        "/api/v1/literature/pilot/status",
        "/api/v1/literature/review/queue",
        "/api/v1/llm/routing/policy",
        "/api/v1/artifacts/current",
    ):
        response = client.get(path)
        assert response.status_code == 200, path
