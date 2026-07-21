"""Traceable Markdown report API tests."""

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


def test_report_generation_inventory_and_retrieval(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=8))

    def override_session() -> Iterator[Session]:
        yield db_session

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        report_artifact_dir=tmp_path / "reports",
    )
    monkeypatch.setattr(
        "backend.api.routers.reports.get_settings",
        lambda: settings,
    )
    app = create_app()
    app.dependency_overrides[get_session] = override_session

    with TestClient(app) as client:
        generated = client.post(
            "/api/v1/reports/generate",
            json={
                "report_type": "experiment_comparison",
                "experiment_ids": ["EXP-001", "EXP-002"],
            },
        )
        report_id = generated.json()["report_id"]
        inventory = client.get("/api/v1/reports")
        retrieved = client.get(f"/api/v1/reports/{report_id}")
        missing = client.get("/api/v1/reports/UNKNOWN")
        invalid = client.post(
            "/api/v1/reports/generate",
            json={
                "report_type": "experiment_comparison",
                "experiment_ids": [],
            },
        )

    assert generated.status_code == 200
    report = generated.json()
    assert "# Experiment Comparison Report" in report["markdown_content"]
    assert "experiment:EXP-001" in report["source_references"]
    assert "Responsible-use statement" in report["markdown_content"]
    assert Path(report["artifact_path"]).exists()
    assert inventory.json()["total"] == 1
    assert retrieved.json()["report_id"] == report_id
    assert missing.status_code == 404
    assert invalid.status_code == 422
