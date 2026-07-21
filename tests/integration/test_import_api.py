"""Experiment import API integration tests."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.api.routers import experiments as experiments_router
from backend.core.config import Settings
from backend.core.database import get_session
from backend.main import create_app


def test_import_api_previews_before_persisting(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = (
        "experiment_id,substrate_a,substrate_b,nco_oh_ratio,"
        "solid_content_pct,viscosity_value,viscosity_unit\n"
        "API-IMPORT-001,PET,Al,1.4,40,850,mPa·s\n"
    ).encode()
    settings = Settings(_env_file=None, upload_dir=tmp_path / "uploads")
    monkeypatch.setattr(experiments_router, "get_settings", lambda: settings)

    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as client:
        preview = client.post(
            "/api/v1/experiments/import/preview",
            files={"file": ("import.csv", content, "text/csv")},
        )
        before_confirm = client.get("/api/v1/experiments/API-IMPORT-001")
        confirmed = client.post(
            "/api/v1/experiments/import",
            files={"file": ("import.csv", content, "text/csv")},
            data={"column_mapping": "{}"},
        )
        after_confirm = client.get("/api/v1/experiments/API-IMPORT-001")

    assert preview.status_code == 200
    assert preview.json()["ready_to_import"] is True
    assert before_confirm.status_code == 404
    assert confirmed.status_code == 200
    assert confirmed.json()["inserted"] == 1
    assert after_confirm.status_code == 200
