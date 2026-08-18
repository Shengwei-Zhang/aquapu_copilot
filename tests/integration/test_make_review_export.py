import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.pilot_assets


def test_make_review_export(tmp_path: Path) -> None:
    result = subprocess.run(
        ["make", "pilot-review-export"],
        capture_output=True,
        check=False,
        text=True,
        env={
            **os.environ,
            "REVIEW_OUTPUT_DIR": str(tmp_path),
        },
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "pilot_human_review_template.xlsx").exists()
