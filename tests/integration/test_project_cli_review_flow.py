import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pilot_assets


def test_project_cli_review_flow(tmp_path: Path) -> None:
    workbook = tmp_path / "review.xlsx"
    export = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "literature",
            "review",
            "export",
            "--output",
            str(workbook),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert export.returncode == 0, export.stderr
    validate = subprocess.run(
        [
            sys.executable,
            "-m",
            "backend.cli",
            "literature",
            "review",
            "validate",
            "--workbook",
            str(workbook),
        ],
        capture_output=True,
        check=False,
        text=True,
    )
    assert validate.returncode == 0, validate.stderr
