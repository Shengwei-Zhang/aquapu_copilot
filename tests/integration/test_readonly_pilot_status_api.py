import pytest
from fastapi.testclient import TestClient

from backend.main import app

pytestmark = pytest.mark.pilot_assets


def test_readonly_pilot_status_api() -> None:
    response = TestClient(app).get("/api/v1/literature/pilot/status")
    assert response.status_code == 200
    payload = response.json()
    assert payload["gold_assertions_passed"] == 179
    assert payload["pilot_machine_ready"] is True
    assert payload["pilot_human_approved"] is False
    assert payload["data_release_status"] == (
        "excluded_pending_human_review"
    )
