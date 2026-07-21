import subprocess

import pytest

pytestmark = pytest.mark.pilot_assets


def test_make_pilot_report() -> None:
    result = subprocess.run(
        ["make", "pilot-report"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "gold=179/179" in result.stdout
