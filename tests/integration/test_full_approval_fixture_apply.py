import hashlib
import shutil
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import get_settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_full_approval_fixture_applies_to_new_workbook(
    tmp_path: Path,
) -> None:
    settings = get_settings()
    review_copy = tmp_path / "approved-review.xlsx"
    source_copy = tmp_path / "source.xlsx"
    output = tmp_path / "approved-output.xlsx"
    shutil.copy2(
        settings.review_path(settings.pilot_review_template_name),
        review_copy,
    )
    shutil.copy2(
        settings.review_path(settings.pilot_extraction_workbook_name),
        source_copy,
    )
    workbook = load_workbook(review_copy)
    for sheet in workbook.worksheets:
        headers = {
            cell.value: index
            for index, cell in enumerate(sheet[1], start=1)
        }
        status_column = headers.get("review_status")
        if status_column is not None:
            for row in range(2, sheet.max_row + 1):
                sheet.cell(row, status_column).value = "approved"
                if headers.get("reviewer"):
                    sheet.cell(row, headers["reviewer"]).value = (
                        "rc-fixture"
                    )
                if headers.get("reviewed_at"):
                    sheet.cell(row, headers["reviewed_at"]).value = (
                        "2026-07-21T00:00:00+00:00"
                    )
                if headers.get("review_comment"):
                    sheet.cell(row, headers["review_comment"]).value = (
                        "full fixture approval"
                    )
    document = workbook["Document_Review"]
    headers = {
        cell.value: index
        for index, cell in enumerate(document[1], start=1)
    }
    for row in range(2, document.max_row + 1):
        document.cell(
            row,
            headers["document_review_status"],
        ).value = "approved"
        document.cell(row, headers["reviewer"]).value = "rc-fixture"
        document.cell(row, headers["reviewed_at"]).value = (
            "2026-07-21T00:00:00+00:00"
        )
        document.cell(row, headers["review_comment"]).value = (
            "document approval"
        )
    workbook.save(review_copy)

    source_checksum = _checksum(source_copy)
    service = HumanReviewService(settings)
    readiness = service.validate_apply_readiness(review_copy)
    assert readiness["validation_failures"] == []
    assert readiness["status"] == "ready_for_release", readiness
    assert readiness["data_release_status"] == "eda_ready"
    service.apply(
        review_workbook=review_copy,
        source_workbook=source_copy,
        output=output,
    )

    assert output.is_file()
    assert _checksum(source_copy) == source_checksum
    target = load_workbook(output, data_only=False)
    table = target["Tables"]
    table_headers = {
        cell.value: index
        for index, cell in enumerate(table[1], start=1)
    }
    release_states = {
        table.cell(row, table_headers["data_release_status"]).value
        for row in range(2, table.max_row + 1)
    }
    assert release_states == {"eda_ready"}
