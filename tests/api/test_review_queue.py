import pytest
from fastapi.testclient import TestClient

from backend.main import app

pytestmark = pytest.mark.pilot_assets


def test_review_queue_is_read_only_service_output() -> None:
    response = TestClient(app).get("/api/v1/literature/review/queue")
    assert response.status_code == 200
    payload = response.json()
    assert payload["total"] == len(payload["items"])
    assert payload["total"] > 0
