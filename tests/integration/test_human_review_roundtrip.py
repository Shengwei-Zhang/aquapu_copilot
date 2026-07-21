import shutil
from pathlib import Path

from openpyxl import load_workbook

from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
)
from scripts.apply_human_review import apply_human_review
from scripts.sync_human_review_log import append_review_log


def test_human_review_roundtrip(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    review = tmp_path / "review.xlsx"
    export_pilot_human_review(list(v311_packages.values()), review)
    workbook = load_workbook(review)
    workbook["Core_Review_Units"]["F2"] = "approved"
    workbook.save(review)
    assert append_review_log(review) == 1
    source = tmp_path / "source.xlsx"
    shutil.copy2(
        Path("data/review/unified_extraction_review_v3_1_1.xlsx"),
        source,
    )
    output = tmp_path / "output.xlsx"
    apply_human_review(
        review_workbook=review,
        source_workbook=source,
        output=output,
    )
    assert output.exists()
