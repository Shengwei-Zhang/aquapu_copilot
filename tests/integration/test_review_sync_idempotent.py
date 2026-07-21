import shutil
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import get_settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def test_review_sync_does_not_duplicate_transition(
    tmp_path: Path,
) -> None:
    settings = get_settings()
    source = settings.review_path(settings.pilot_review_template_name)
    review_copy = tmp_path / "review.xlsx"
    shutil.copy2(source, review_copy)
    workbook = load_workbook(review_copy)
    sheet = workbook["Core_Review_Units"]
    headers = {
        cell.value: index
        for index, cell in enumerate(sheet[1], start=1)
    }
    row = 2
    sheet.cell(row, headers["review_status"]).value = "approved"
    sheet.cell(row, headers["reviewer"]).value = "rc-fixture"
    sheet.cell(row, headers["reviewed_at"]).value = (
        "2026-07-21T00:00:00+00:00"
    )
    sheet.cell(row, headers["review_comment"]).value = "idempotency"
    workbook.save(review_copy)

    service = HumanReviewService(settings)
    assert service.sync_log(review_copy) == 1
    assert service.sync_log(review_copy) == 0
    assert (
        load_workbook(review_copy)["Human_Review_Log"].max_row == 2
    )
