"""Experiment API integration tests."""

from collections.abc import Iterator

from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.core.database import get_session
from backend.main import create_app
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments


def test_experiment_list_and_detail_api(db_session: Session) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=6))

    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as client:
        list_response = client.get(
            "/api/v1/experiments",
            params={"limit": 3, "nco_oh_min": 1.0, "nco_oh_max": 2.0},
        )
        options_response = client.get("/api/v1/experiments/options")
        detail_response = client.get("/api/v1/experiments/EXP-001")
        similar_response = client.get(
            "/api/v1/experiments/EXP-001/similar",
            params={"limit": 3},
        )
        missing_response = client.get("/api/v1/experiments/DOES-NOT-EXIST")

    assert list_response.status_code == 200
    assert list_response.json()["total"] == 6
    assert len(list_response.json()["items"]) == 3
    assert options_response.status_code == 200
    assert options_response.json()["polyols"]
    assert detail_response.status_code == 200
    assert detail_response.json()["experiment_id"] == "EXP-001"
    assert len(detail_response.json()["components"]) == 6
    assert similar_response.status_code == 200
    assert len(similar_response.json()["items"]) == 3
    assert missing_response.status_code == 404
