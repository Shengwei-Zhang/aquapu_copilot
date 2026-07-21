from pathlib import Path

from backend.core.config import Settings
from backend.services.artifact_manifest import ArtifactManifestService


def test_manifest_detects_checksum_change(tmp_path: Path) -> None:
    review = tmp_path / "review"
    evaluation = tmp_path / "evaluation"
    review.mkdir()
    evaluation.mkdir()
    workbook = review / "unified_extraction_review_v3_1_1.xlsx"
    workbook.write_bytes(b"original")
    settings = Settings(
        _env_file=None,
        review_output_dir=review,
        evaluation_output_dir=evaluation,
    )
    service = ArtifactManifestService(settings)
    manifest = service.build()
    workbook.write_bytes(b"changed")

    row = next(
        item
        for item in service.validate(manifest)
        if item["check_code"] == "checksum_valid"
        and item["artifact_id"] == "current.extraction_review"
    )
    assert row["passed"] is False
