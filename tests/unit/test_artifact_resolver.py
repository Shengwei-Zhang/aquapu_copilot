from pathlib import Path

from openpyxl import Workbook

from backend.core.config import Settings
from backend.services.artifact_manifest import ArtifactManifestService


def test_artifact_resolver_returns_only_current_artifact(
    tmp_path: Path,
) -> None:
    review = tmp_path / "review"
    review.mkdir()
    workbook_path = review / "unified_extraction_review_v3_1_1.xlsx"
    Workbook().save(workbook_path)
    settings = Settings(
        _env_file=None,
        evaluation_output_dir=tmp_path,
        review_output_dir=review,
    )
    service = ArtifactManifestService(settings)
    service.write()

    entry = service.resolve("extraction_review")
    assert entry.status == "current"
    assert service.resolve_path("extraction_review").is_file()
