from openpyxl import Workbook

from backend.services.literature.ai_review import (
    AI_REVIEW_COLUMNS,
    _write_ai_review_fields,
)
from backend.services.literature.human_review_v311 import _ensure_headers


def test_apply_ai_does_not_set_eda_ready() -> None:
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

    assert (
        sheet.cell(2, headers["data_release_status"]).value
        == "excluded_pending_human_review"
    )
    assert sheet.cell(2, headers["analysis_sandbox_ready"]).value is True
    assert sheet.cell(2, headers["modeling_ready"]).value is False
    assert sheet.cell(2, headers["analysis_eligibility"]).value == "included"
    assert sheet.cell(2, headers["modeling_eligibility"]).value == "excluded"
    assert sheet.cell(2, headers["requires_human_signoff"]).value is True

    sheet.append(["ENTITY-2"])
    _write_ai_review_fields(
        sheet,
        3,
        headers,
        {
            "review_status": "needs_followup",
            "evidence_checked": False,
            "source_page_checked": False,
        },
        False,
    )
    assert sheet.cell(3, headers["ai_candidate_eligible"]).value is False
    assert sheet.cell(3, headers["analysis_eligibility"]).value == "excluded"
    assert (
        sheet.cell(3, headers["exclusion_reason"]).value
        == "unresolved_evidence_gap"
    )
