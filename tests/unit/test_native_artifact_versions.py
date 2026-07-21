import pytest

from backend.services.artifact_manifest import ArtifactManifestService

pytestmark = pytest.mark.pilot_assets


def test_native_versions_are_read_from_artifact_content() -> None:
    artifacts = {
        item.artifact_id: item
        for item in ArtifactManifestService().build().artifacts
    }
    current = artifacts["current.evaluation_report_json"]
    baseline = artifacts["source.baseline_report"]

    assert current.native_schema_version.endswith("v3.1.1")
    assert current.native_routing_policy_version == "ds-routing-v1.2"
    assert current.metadata_source == "content:json"
    assert current.metadata_verified is True
    assert baseline.native_schema_version.endswith("v3.1")
    assert baseline.native_routing_policy_version == "unknown"
