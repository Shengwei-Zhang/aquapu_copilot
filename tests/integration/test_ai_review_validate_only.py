from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def test_ai_review_validate_only(
    ai_review_workspace: tuple[Settings, Path, Path, Path],
) -> None:
    settings, review, source, output = ai_review_workspace

    service = HumanReviewService(settings)
    result = service.validate_apply_readiness(review)

    assert result["status"] == "not_ready_for_human_release"
    assert result["ai_review_gate_passed"] is True
    assert result["final_human_signoff"] is False
    assert result["pilot_human_approved"] is False
    assert (
        result["data_release_status"]
        == "excluded_pending_human_review"
    )
    assert result["analysis_sandbox_ready"] is True
    assert result["modeling_ready"] is False
    with pytest.raises(
        ValueError,
        match="must use the apply-ai command",
    ):
        service.apply(
            review_workbook=review,
            source_workbook=source,
            output=output,
        )
