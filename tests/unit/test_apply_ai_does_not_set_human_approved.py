from openpyxl import Workbook

from backend.services.literature.ai_review import (
    AI_REVIEW_COLUMNS,
    _write_ai_review_fields,
)
from backend.services.literature.human_review_v311 import _ensure_headers


def test_apply_ai_does_not_set_human_approved() -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["entity_id"])
    sheet.append(["ENTITY-1"])
    headers = _ensure_headers(sheet, AI_REVIEW_COLUMNS)

    _write_ai_review_fields(
        sheet,
        2,
        headers,
        {
            "review_status": "approved",
            "evidence_checked": True,
            "source_page_checked": True,
        },
        False,
    )

    assert sheet.cell(2, headers["ai_reviewer_type"]).value == "llm"
    assert sheet.cell(2, headers["final_human_signoff"]).value is False
    assert sheet.cell(2, headers["pilot_human_approved"]).value is False
