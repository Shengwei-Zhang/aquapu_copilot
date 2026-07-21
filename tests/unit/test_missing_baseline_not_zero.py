from pathlib import Path

from backend.services.literature.unified_export_v311 import (
    build_diff_rows,
    build_v311_report,
    load_diff_baseline,
)


def test_missing_baseline_not_zero(v311_packages: dict) -> None:
    baseline = load_diff_baseline(Path("does-not-exist.json"))
    rows = build_diff_rows(
        build_v311_report(list(v311_packages.values())),
        baseline,
    )
    assert baseline["baseline_status"] == "missing"
    assert all(row["before"] is None for row in rows)
    assert all(row["delta"] is None for row in rows)
    assert all(row["comparison_valid"] is False for row in rows)
