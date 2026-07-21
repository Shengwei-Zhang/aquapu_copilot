from pathlib import Path

from backend.services.literature.unified_export_v311 import (
    load_diff_baseline,
)


def test_unreadable_baseline_not_zero(tmp_path: Path) -> None:
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text("{broken", encoding="utf-8")
    baseline = load_diff_baseline(baseline_path)
    assert baseline["baseline_status"] == "unreadable"
    assert baseline["comparison_valid"] is False
    assert baseline["documents"] == {}
