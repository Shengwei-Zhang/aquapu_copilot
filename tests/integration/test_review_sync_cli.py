import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import get_settings

pytestmark = pytest.mark.pilot_assets


def _statuses(path: Path) -> list[str | None]:
    sheet = load_workbook(path, data_only=False)["Core_Review_Units"]
    return [sheet.cell(row=row, column=6).value for row in range(2, sheet.max_row + 1)]


def test_review_sync_cli_preserves_review_statuses(
    tmp_path: Path,
) -> None:
    source = get_settings().review_path(
        get_settings().pilot_review_template_name
    )
    workbook = tmp_path / "review.xlsx"
    shutil.copy2(source, workbook)
    before = _statuses(workbook)

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "literature",
            "review",
            "sync",
            "--workbook",
            str(workbook),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert _statuses(workbook) == before
