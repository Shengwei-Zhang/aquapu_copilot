from backend.services.artifact_manifest import ArtifactManifestService


def test_aggregate_route_log_is_not_registered_as_single_raw_log() -> None:
    service = ArtifactManifestService()
    manifest = service.build()
    aggregate = next(
        item
        for item in manifest.artifacts
        if item.artifact_id
        == "source.deepseek_route_validation_aggregate"
    )

    assert aggregate.artifact_type == (
        "deepseek_route_validation_aggregate"
    )
    semantic_rows = [
        row
        for row in service.validate(manifest)
        if row["check_code"]
        in {
            "artifact_type_matches_content",
            "aggregate_artifact_not_marked_as_single_raw_log",
        }
    ]
    assert all(row["passed"] for row in semantic_rows)
