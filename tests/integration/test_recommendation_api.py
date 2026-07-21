"""Bounded next-experiment API integration test."""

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


def test_recommendation_api_returns_three_bounded_candidates(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=55))

    def override_session() -> Iterator[Session]:
        yield db_session

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        model_artifact_dir=tmp_path / "models",
    )
    monkeypatch.setattr(
        "backend.api.routers.recommendations.get_settings",
        lambda: settings,
    )
    app = create_app()
    app.dependency_overrides[get_session] = override_session
    payload = {
        "substrate_a": "PVC",
        "substrate_b": "textile",
        "minimum_dry_peel_n_15mm": 4.0,
        "minimum_wet_peel_n_15mm": 2.0,
        "viscosity_min_mpas": 500,
        "viscosity_max_mpas": 5000,
        "minimum_solid_content_pct": 30,
        "approved_polyols": [
            "Polyester-2000",
            "Polyether-2000",
            "Polycarbonate-2000",
        ],
        "approved_diisocyanates": ["IPDI", "H12MDI"],
        "allow_crosslinker": False,
        "candidate_pool_size": 120,
        "variable_ranges": [{"feature": "nco_oh_ratio", "minimum": 1.2, "maximum": 1.7}],
    }

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/recommendations/generate",
            json=payload,
        )

    assert response.status_code == 200
    result = response.json()
    assert len(result["selected_candidates"]) == 3
    assert set(result["model_ids"]) == {
        "dry_peel_n_15mm",
        "wet_peel_n_15mm",
        "viscosity_mpas",
    }
    for candidate in result["selected_candidates"]:
        formulation = candidate["formulation_variables"]
        assert formulation["polyol"] in payload["approved_polyols"]
        assert formulation["diisocyanate"] in payload["approved_diisocyanates"]
        assert formulation["crosslinker_wt_pct"] == 0
        assert 1.2 <= candidate["process_variables"]["nco_oh_ratio"] <= 1.7
        assert candidate["nearest_historical_experiments"]
        assert candidate["recommended_validation_tests"]
        assert 0 <= candidate["out_of_distribution_score"] <= 1
