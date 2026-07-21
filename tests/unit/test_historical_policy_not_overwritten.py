import pytest

from backend.services.artifact_manifest import ArtifactManifestService

pytestmark = pytest.mark.pilot_assets


def test_historical_final_audit_policy_is_not_overwritten() -> None:
    artifacts = ArtifactManifestService().build().artifacts
    raw_logs = [
        item
        for item in artifacts
        if item.artifact_type == "deepseek_raw_log"
    ]

    assert len(raw_logs) == 2
    assert {
        item.native_routing_policy_version for item in raw_logs
    } == {"ds-routing-v1.1"}
    assert all(
        "sidecar:deepseek_v3_1_1_usage.csv"
        in item.metadata_source
        for item in raw_logs
    )
