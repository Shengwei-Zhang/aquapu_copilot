import json
from pathlib import Path

from backend.services.literature.unified_export_v311 import (
    build_diff_rows,
    build_v311_report,
    load_diff_baseline,
)


def test_valid_baseline_diff(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    report = build_v311_report(list(v311_packages.values()))
    path = tmp_path / "baseline.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": (
                    "unified-literature-semantic-hardening-v3.1"
                ),
                "documents": report["documents"],
            }
        ),
        encoding="utf-8",
    )
    baseline = load_diff_baseline(path)
    rows = build_diff_rows(report, baseline)
    assert baseline["baseline_status"] == "loaded"
    assert all(row["comparison_valid"] for row in rows)
    assert all(row["delta"] == 0 for row in rows)
