from backend.services.artifact_manifest import ArtifactManifestService


def test_manifest_rejects_multiple_current_artifacts_per_family() -> None:
    service = ArtifactManifestService()
    manifest = service.build()
    current = next(item for item in manifest.artifacts if item.status == "current")
    duplicate = current.model_copy(
        update={"artifact_id": f"{current.artifact_id}.duplicate"}
    )
    invalid = manifest.model_copy(
        update={"artifacts": [*manifest.artifacts, duplicate]}
    )

    row = next(
        item
        for item in service.validate(invalid)
        if item["check_code"] == "current_unique"
    )
    assert row["passed"] is False
