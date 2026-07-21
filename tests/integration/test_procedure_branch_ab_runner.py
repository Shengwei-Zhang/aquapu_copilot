import subprocess
import sys

import pytest

pytestmark = pytest.mark.pilot_assets


def test_procedure_branch_ab_runner() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/run_procedure_branch_ab_test.py",
            "--document-id",
            "LIT-BCAE462C8926",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
