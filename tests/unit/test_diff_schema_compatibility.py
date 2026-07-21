import json
from pathlib import Path

from backend.services.literature.unified_export_v311 import (
    load_diff_baseline,
)


def test_diff_schema_compatibility(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps({"schema_version": "v2", "documents": {}}),
        encoding="utf-8",
    )
    baseline = load_diff_baseline(baseline_path)
    assert baseline["baseline_status"] == "schema_incompatible"
    assert baseline["comparison_valid"] is False
