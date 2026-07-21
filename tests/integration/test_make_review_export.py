import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.pilot_assets


def test_make_review_export() -> None:
    result = subprocess.run(
        ["make", "pilot-review-export"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert Path("data/review/pilot_human_review_template.xlsx").exists()
