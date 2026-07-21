import pytest
from fastapi.testclient import TestClient

from backend.main import app
from backend.services.artifact_manifest import ArtifactManifestService

pytestmark = pytest.mark.pilot_assets


def test_current_artifacts_match_manifest() -> None:
    response = TestClient(app).get("/api/v1/artifacts/current")
    assert response.status_code == 200
    payload = response.json()
    expected = {
        item.artifact_id
        for item in ArtifactManifestService().load().artifacts
        if item.status == "current"
    }
    assert {item["artifact_id"] for item in payload} == expected
    assert all(item["file_exists"] for item in payload)
