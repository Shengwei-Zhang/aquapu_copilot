from pathlib import Path

from backend.core.config import Settings
from backend.services.artifact_manifest import ArtifactManifestService


def test_artifact_manifest(tmp_path: Path) -> None:
    review = tmp_path / "review"
    evaluation = tmp_path / "evaluation"
    review.mkdir()
    evaluation.mkdir()
    (review / "unified_extraction_review_v3_1_1.xlsx").write_bytes(b"x")
    settings = Settings(
        _env_file=None,
        review_output_dir=review,
        evaluation_output_dir=evaluation,
    )
    path = ArtifactManifestService(settings).write()
    manifest = ArtifactManifestService(settings).build()
    extraction = next(
        item
        for item in manifest.artifacts
        if item.artifact_type == "extraction_review"
    )
    assert path.exists()
    assert extraction.checksum
    assert manifest.current_routing_policy_version == "ds-routing-v1.2"
