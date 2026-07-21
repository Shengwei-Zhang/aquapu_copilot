from pathlib import Path

from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
)
from scripts.validate_review_workbook import validate_review_workbook


def test_improved_review_workbook_export(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    path = tmp_path / "improved.xlsx"
    export_pilot_human_review(list(v311_packages.values()), path)
    checks = validate_review_workbook(path)
    assert all(item["passed"] for item in checks)
