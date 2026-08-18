from datetime import UTC, datetime
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.ai_review import AIReviewFollowupResolution
from backend.services.literature.human_review import (
    AIReviewService,
    ai_review_statistics,
)

pytestmark = pytest.mark.pilot_assets


def test_ai_review_followup_resolution(
    ai_review_workspace: tuple[Settings, Path, Path, Path],
) -> None:
    settings, review, source, output = ai_review_workspace
    service = AIReviewService(settings)
    assert service.sync_log(review) == 68
    assert service.sync_log(review) == 0
    resolution = AIReviewFollowupResolution(
        review_unit_id=(
            "RU-ReviewDecision-REV31-LIT-BF8CB545F1A3-"
            "invalid_characterization_observation-invalid-title-fragments"
        ),
        document_id="LIT-BF8CB545F1A3",
        entity_type="ReviewDecision",
        entity_id=(
            "REV31-LIT-BF8CB545F1A3-"
            "invalid_characterization_observation-invalid-title-fragments"
        ),
        final_status="modified",
        original_value=(
            "Rejected 3 title-only or non-scientific observations."
        ),
        approved_value=(
            "The three TGA observations are evidence-backed and retained."
        ),
        change_reason=(
            "The final package and cited PDF pages retain three explicit "
            "scientific TGA observations."
        ),
        review_comment="Verified on PDF page indexes 45, 59, and 66.",
        evidence=[
            {
                "observation_id": "OBS-1",
                "pdf_page_index": 45,
                "printed_page_label": "37",
                "source_quote": "Evidence-backed TGA statement.",
            }
        ],
        source_pages=[45, 59, 66],
        analysis_eligibility="included",
        resolved_at=datetime.now(UTC),
    )

    service.resolve_followup(review, resolution)

    assert all(row["passed"] for row in service.validate(review))
    stats = ai_review_statistics(review)
    assert stats["modified_count"] == 20
    assert stats["needs_followup_count"] == 0
    assert service.sync_log(review) == 1
    assert service.sync_log(review) == 0
    result = service.apply(
        review_workbook=review,
        source_workbook=source,
        output=output,
    )
    assert result["followup_report"].is_file()
    workbook = load_workbook(output, read_only=True, data_only=False)
    sheet = workbook["Review_Decisions"]
    headers = [cell.value for cell in sheet[1]]
    rows = [
        dict(zip(headers, values, strict=False))
        for values in sheet.iter_rows(min_row=2, values_only=True)
    ]
    resolved = next(
        row
        for row in rows
        if row.get("decision_id") == resolution.entity_id
    )
    assert resolved["ai_review_status"] == "modified"
    assert resolved["ai_candidate_eligible"] is True
    assert resolved["analysis_eligibility"] == "included"
    assert resolved["pilot_human_approved"] is False
