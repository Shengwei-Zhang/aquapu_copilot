from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def test_ai_review_sync_idempotent(
    ai_review_workspace: tuple[Settings, Path, Path, Path],
) -> None:
    settings, review, _, _ = ai_review_workspace
    service = HumanReviewService(settings)

    assert service.sync_log(review) == 68
    assert service.sync_log(review) == 0
