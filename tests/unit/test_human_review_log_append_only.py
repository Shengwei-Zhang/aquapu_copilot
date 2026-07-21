from pathlib import Path

from openpyxl import load_workbook

from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
)
from scripts.sync_human_review_log import append_review_log


def test_human_review_log_append_only(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    path = tmp_path / "review.xlsx"
    export_pilot_human_review(list(v311_packages.values()), path)
    workbook = load_workbook(path)
    workbook["Core_Review_Units"]["F2"] = "approved"
    workbook.save(path)
    assert append_review_log(path) == 1
    first_rows = load_workbook(path)["Human_Review_Log"].max_row
    assert append_review_log(path) == 0
    assert load_workbook(path)["Human_Review_Log"].max_row == first_rows
