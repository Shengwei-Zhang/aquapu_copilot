import shutil
from pathlib import Path

from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
)
from scripts.apply_human_review import apply_human_review


def test_apply_review_does_not_overwrite_source(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    source = tmp_path / "source.xlsx"
    shutil.copy2(
        Path("data/review/unified_extraction_review_v3_1_1.xlsx"),
        source,
    )
    before = source.read_bytes()
    review = tmp_path / "review.xlsx"
    output = tmp_path / "reviewed.xlsx"
    export_pilot_human_review(list(v311_packages.values()), review)
    backup = apply_human_review(
        review_workbook=review,
        source_workbook=source,
        output=output,
    )
    assert source.read_bytes() == before
    assert backup.exists()
    assert output.exists()
