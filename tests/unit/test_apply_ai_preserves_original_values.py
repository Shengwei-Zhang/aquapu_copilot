from openpyxl import Workbook

from backend.services.literature.ai_review import (
    AI_REVIEW_COLUMNS,
    _write_ai_review_fields,
)
from backend.services.literature.human_review_v311 import _ensure_headers


def test_apply_ai_preserves_original_values() -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["table_id", "caption"])
    sheet.append(["TABLE-1", "machine caption"])
    headers = _ensure_headers(sheet, AI_REVIEW_COLUMNS)

    _write_ai_review_fields(
        sheet,
        2,
        headers,
        {
            "review_status": "modified",
            "reviewed_at": "2026-07-21T18:17:23+08:00",
            "original_value": "machine caption",
            "approved_value": "AI candidate caption",
            "change_reason": "Evidence-backed correction.",
            "evidence_checked": True,
            "source_page_checked": True,
        },
        False,
    )

    assert sheet["B2"].value == "machine caption"
    assert (
        sheet.cell(2, headers["ai_original_value"]).value
        == "machine caption"
    )
    assert (
        sheet.cell(2, headers["ai_approved_value"]).value
        == "AI candidate caption"
    )
