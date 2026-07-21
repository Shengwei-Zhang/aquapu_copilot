import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import get_settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_nonempty_review_sync_uses_only_temporary_copy(
    tmp_path: Path,
) -> None:
    settings = get_settings()
    template = settings.review_path(settings.pilot_review_template_name)
    extraction = settings.review_path(
        settings.pilot_extraction_workbook_name
    )
    template_checksum = _checksum(template)
    extraction_checksum = _checksum(extraction)
    review_copy = tmp_path / "review.xlsx"
    shutil.copy2(template, review_copy)

    workbook = load_workbook(review_copy)
    sheet = workbook["Core_Review_Units"]
    headers = {
        cell.value: index
        for index, cell in enumerate(sheet[1], start=1)
    }
    row = next(
        number
        for number in range(2, sheet.max_row + 1)
        if sheet.cell(number, headers["priority"]).value in {"P1", "P2"}
    )
    sheet.cell(row, headers["review_status"]).value = "approved"
    sheet.cell(row, headers["reviewer"]).value = "rc-fixture"
    sheet.cell(row, headers["reviewed_at"]).value = (
        "2026-07-21T00:00:00+00:00"
    )
    sheet.cell(row, headers["review_comment"]).value = "fixture approval"
    workbook.save(review_copy)

    service = HumanReviewService(settings)
    assert service.sync_log(review_copy) == 1
    assert (
        load_workbook(review_copy)["Human_Review_Log"].max_row == 2
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "literature",
            "review",
            "apply",
            "--review-workbook",
            str(review_copy),
            "--validate-only",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "not_ready_for_release" in result.stdout
    assert _checksum(template) == template_checksum
    assert _checksum(extraction) == extraction_checksum
