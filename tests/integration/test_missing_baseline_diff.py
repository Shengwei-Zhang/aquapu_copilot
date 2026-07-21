from pathlib import Path

from backend.services.literature.unified_export_v311 import (
    build_diff_rows,
    build_v311_report,
    load_diff_baseline,
)


def test_missing_baseline_diff(v311_packages: dict) -> None:
    rows = build_diff_rows(
        build_v311_report(list(v311_packages.values())),
        load_diff_baseline(Path("missing-v31-baseline.xlsx")),
    )
    assert all(
        row["comparison_valid"] is False
        and row["before"] is None
        and row["delta"] is None
        for row in rows
    )
