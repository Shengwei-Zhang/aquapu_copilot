import subprocess
import sys
from pathlib import Path

import pytest

from backend.core.config import get_settings

pytestmark = pytest.mark.pilot_assets


def test_review_apply_validate_only_is_not_ready(
    tmp_path: Path,
) -> None:
    output = tmp_path / "must-not-exist.xlsx"
    workbook = get_settings().review_path(
        get_settings().pilot_review_template_name
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "literature",
            "review",
            "apply",
            "--review-workbook",
            str(workbook),
            "--output",
            str(output),
            "--validate-only",
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert '"status": "not_ready_for_release"' in result.stdout
    assert '"pilot_human_approved": false' in result.stdout
    assert not output.exists()
