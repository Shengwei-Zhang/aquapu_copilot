from backend.services.artifact_manifest import ArtifactManifestService


def test_manifest_rejects_dependency_cycle() -> None:
    service = ArtifactManifestService()
    manifest = service.build()
    item = manifest.artifacts[0]
    cyclic = item.model_copy(
        update={"depends_on_artifact_ids": [item.artifact_id]}
    )
    invalid = manifest.model_copy(
        update={"artifacts": [cyclic, *manifest.artifacts[1:]]}
    )

    row = next(
        result
        for result in service.validate(invalid)
        if result["check_code"] == "dependency_graph_acyclic"
    )
    assert row["passed"] is False
