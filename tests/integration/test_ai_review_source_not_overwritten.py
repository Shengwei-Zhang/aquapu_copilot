import hashlib
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.services.literature.human_review import HumanReviewService

pytestmark = pytest.mark.pilot_assets


def _checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_ai_review_source_not_overwritten(
    ai_review_workspace: tuple[Settings, Path, Path, Path],
) -> None:
    settings, review, source, output = ai_review_workspace
    before = _checksum(source)

    HumanReviewService(settings).apply_ai(
        review_workbook=review,
        source_workbook=source,
        output=output,
    )

    assert _checksum(source) == before
    assert output != source
