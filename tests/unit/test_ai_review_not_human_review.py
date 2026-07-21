from datetime import UTC, datetime

from backend.domain.ai_review import AIReviewMetadata, AIReviewReadiness


def test_ai_review_not_human_review() -> None:
    metadata = AIReviewMetadata(
        source_workbook="data/review/source.xlsx",
        review_workbook="data/review/ai_review/review.xlsx",
        review_requirements="requirements.md",
        analysis_sandbox_ready=True,
        created_at=datetime.now(UTC),
        source_checksum="a" * 64,
        review_checksum="b" * 64,
    )
    readiness = AIReviewReadiness(
        status="not_ready_for_human_release",
        validation_passed=True,
        ai_review_gate_passed=True,
        analysis_sandbox_ready=True,
    )

    assert metadata.review_type == "independent_ai_review"
    assert metadata.final_human_signoff is False
    assert metadata.pilot_human_approved is False
    assert readiness.status == "not_ready_for_human_release"
