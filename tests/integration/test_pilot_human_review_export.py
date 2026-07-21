from pathlib import Path

from openpyxl import load_workbook

from backend.services.literature.human_review_v311 import (
    SHEET_NAMES,
    export_pilot_human_review,
)


def test_pilot_human_review_export(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    path = tmp_path / "human_review.xlsx"
    export_pilot_human_review(list(v311_packages.values()), path)
    workbook = load_workbook(path, read_only=True)
    assert tuple(workbook.sheetnames) == SHEET_NAMES
    summary = workbook["Review_Summary"]
    assert summary.max_row >= 5
    assert workbook["Human_Review_Log"].max_row == 1
