from datetime import UTC, datetime

from backend.domain.ai_review import AIReviewMetadata


def test_ai_review_metadata_has_no_local_absolute_paths() -> None:
    metadata = AIReviewMetadata(
        source_workbook=(
            "data/review/unified_extraction_review_v3_1_1.xlsx"
        ),
        review_workbook=(
            "data/review/ai_review/"
            "pilot_human_review_gpt56_reviewed.xlsx"
        ),
        review_requirements="AquaPU_GPT56_Human_Review_Requirements.md",
        analysis_sandbox_ready=True,
        created_at=datetime.now(UTC),
        source_checksum="a" * 64,
        review_checksum="b" * 64,
    )
    payload = metadata.model_dump(mode="json")

    assert payload["ai_review_completed"] is True
    assert payload["pilot_human_approved"] is False
    assert payload["modeling_ready"] is False
    assert not payload["source_workbook"].startswith("/")
    assert not payload["review_workbook"].startswith("/")
