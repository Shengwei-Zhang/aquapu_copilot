from pathlib import Path

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.services.literature.human_review_v311 import (
    export_pilot_human_review,
    validate_approval_consistency,
)


def test_excel_python_approval_consistency(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    settings = Settings(_env_file=None)
    path = tmp_path / "review.xlsx"
    export_pilot_human_review(
        list(v311_packages.values()),
        path,
        settings=settings,
    )
    workbook = load_workbook(path, data_only=False)
    assert validate_approval_consistency(
        workbook,
        {},
        settings=settings,
    ) == []
