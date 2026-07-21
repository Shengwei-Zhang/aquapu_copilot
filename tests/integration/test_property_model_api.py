"""Property analytics and model lifecycle API tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import get_session
from backend.main import create_app
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments


def test_property_analytics_and_model_lifecycle(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=45))

    def override_session() -> Iterator[Session]:
        yield db_session

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        model_artifact_dir=tmp_path / "models",
    )
    monkeypatch.setattr(
        "backend.api.routers.property_models.get_settings",
        lambda: settings,
    )
    app = create_app()
    app.dependency_overrides[get_session] = override_session

    with TestClient(app) as client:
        analytics_response = client.get(
            "/api/v1/analytics/properties/dry_peel_n_15mm",
            params={"group_by": "formulation_family"},
        )
        train_response = client.post(
            "/api/v1/models/train",
            json={
                "target": "dry_peel_n_15mm",
                "model_scope": "pre_experiment",
            },
        )
        model_id = train_response.json()["model_id"]
        list_response = client.get("/api/v1/models")
        card_response = client.get(f"/api/v1/models/{model_id}/metrics")
        missing_response = client.get("/api/v1/models/UNKNOWN")

    assert analytics_response.status_code == 200
    assert analytics_response.json()["available_count"] > 0
    assert train_response.status_code == 200
    card = train_response.json()
    assert {item["algorithm"] for item in card["metrics"]} == {
        "median_baseline",
        "elastic_net",
        "random_forest",
        "extra_trees",
    }
    assert card["predictions"]
    assert card["feature_importance"]
    assert Path(card["artifact_path"]).exists()
    assert list_response.json()["total"] == 1
    assert card_response.status_code == 200
    assert missing_response.status_code == 404
