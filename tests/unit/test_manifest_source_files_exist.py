import pytest

from backend.services.artifact_manifest import ArtifactManifestService

pytestmark = pytest.mark.pilot_assets


def test_manifest_current_artifact_sources_exist() -> None:
    service = ArtifactManifestService()
    manifest = service.build()
    current_ids = {
        item.artifact_id
        for item in manifest.artifacts
        if item.status == "current"
    }
    rows = [
        row
        for row in service.validate(manifest)
        if row["check_code"] == "source_files_exist"
        and row["artifact_id"] in current_ids
    ]
    assert rows
    assert all(row["passed"] for row in rows)
