from pathlib import Path

from openpyxl import load_workbook

from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
)


def test_review_summary_formulas(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    path = tmp_path / "review.xlsx"
    export_pilot_human_review(list(v311_packages.values()), path)
    sheet = load_workbook(path, data_only=False)["Review_Summary"]
    assert all(
        isinstance(row[1].value, str) and row[1].value.startswith("=")
        for row in sheet.iter_rows(min_row=2)
    )
    assert sheet["B17"].value.startswith("=AND(")
