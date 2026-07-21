import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.pilot_assets


def test_report_artifact_manifest() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "backend.cli", "literature", "report"],
        capture_output=True,
        check=False,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(
        Path("data/evaluation/artifact_manifest.json").read_text(
            encoding="utf-8"
        )
    )
    paths = {item["path"] for item in payload["artifacts"]}
    assert (
        "data/evaluation/unified_extraction_v3_1_1_report.json"
        in paths
    )
