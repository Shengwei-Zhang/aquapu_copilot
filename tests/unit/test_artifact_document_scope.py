import pytest

from backend.services.artifact_manifest import ArtifactManifestService

pytestmark = pytest.mark.pilot_assets


def test_single_document_artifact_scopes_match_content() -> None:
    service = ArtifactManifestService()
    manifest = service.build()
    gold = [
        item
        for item in manifest.artifacts
        if item.artifact_type == "gold_assertions"
    ]
    raw = [
        item
        for item in manifest.artifacts
        if item.artifact_type == "deepseek_raw_log"
    ]

    assert len(gold) == 2
    assert len(raw) == 2
    assert all(len(item.document_ids) == 1 for item in [*gold, *raw])
    scope_rows = [
        row
        for row in service.validate(manifest)
        if row["check_code"]
        == "artifact_document_scope_matches_content"
    ]
    assert all(row["passed"] for row in scope_rows)
