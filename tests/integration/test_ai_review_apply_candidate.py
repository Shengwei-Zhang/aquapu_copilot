import csv
from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.core.config import Settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def test_ai_review_apply_candidate(
    ai_review_workspace: tuple[Settings, Path, Path, Path],
) -> None:
    settings, review, source, output = ai_review_workspace
    service = HumanReviewService(settings)
    service.sync_log(review)
    service.sync_log(review)
    output.write_bytes(b"incomplete candidate")

    result = service.apply_ai(
        review_workbook=review,
        source_workbook=source,
        output=output,
    )

    assert result["output"] == output
    assert output.is_file()
    workbook = load_workbook(output, read_only=True, data_only=False)
    metadata = {
        row[0]: row[1]
        for row in workbook["AI_Review_Metadata"].iter_rows(
            min_row=2,
            values_only=True,
        )
    }
    assert metadata["reviewer_type"] == "llm"
    assert metadata["pilot_human_approved"] is False
    assert metadata["analysis_sandbox_ready"] is True
    assert metadata["modeling_ready"] is False
    assert result["heterogeneous_batch"].is_file()
    with result["heterogeneous_batch"].open(
        encoding="utf-8",
        newline="",
    ) as handle:
        batch_ids = {
            row["document_id"] for row in csv.DictReader(handle)
        }
    assert batch_ids == {
        "LIT-1424950D5CED",
        "LIT-D2F731304021",
        "LIT-EF260825E03E",
    }
    assert not any(
        path.name.startswith(".apply-ai-")
        for path in output.parent.iterdir()
    )
