import csv
from pathlib import Path

from openpyxl import Workbook

from backend.services.literature.ai_review import sync_ai_review_log


def test_ai_review_actor_type(tmp_path: Path) -> None:
    path = tmp_path / "ai_review.xlsx"
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.title = "Core_Review_Units"
    sheet.append(
        [
            "review_unit_id",
            "document_id",
            "entity_type",
            "entity_id",
            "priority",
            "review_status",
            "reviewer",
            "reviewed_at",
            "review_comment",
            "evidence_checked",
            "source_page_checked",
        ]
    )
    sheet.append(
        [
            "RU-1",
            "DOC-1",
            "Table",
            "TABLE-1",
            "P0",
            "approved",
            "GPT-5.6 assisted review",
            "2026-07-21T18:17:23+08:00",
            "Verified.",
            True,
            True,
        ]
    )
    workbook.save(path)

    assert sync_ai_review_log(path) == 1
    with (tmp_path / "ai_review_log.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        row = next(csv.DictReader(handle))

    assert row["review_actor_type"] == "llm"
    assert row["review_actor"] == "GPT-5.6 Thinking"
    assert row["review_stage"] == "independent_ai_review"
