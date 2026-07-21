import csv
import shutil
from pathlib import Path

from backend.core.config import Settings
from backend.services.literature.human_review_v311 import (
    build_review_workbook_rows,
)
from backend.services.literature.unified_export_v311 import (
    PilotReportingService,
)


def test_reporting_snapshot_consistency(
    v311_packages: dict,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        evaluation_output_dir=tmp_path,
    )
    shutil.copy2(
        Path("data/evaluation/deepseek_v3_1_1_usage.csv"),
        tmp_path / "deepseek_v3_1_1_usage.csv",
    )
    service = PilotReportingService(settings)
    snapshot = service.create_snapshot(list(v311_packages.values()))
    service.export_snapshot(snapshot)
    acceptance = snapshot.report["acceptance"]
    markdown = (
        tmp_path / "unified_extraction_v3_1_1_report.md"
    ).read_text(encoding="utf-8")
    assert (
        f"{acceptance['gold_assertions_passed']}/"
        f"{acceptance['gold_assertions_total']}"
    ) in markdown
    assert snapshot.report["routing_policy_version"] in markdown
    core = build_review_workbook_rows(
        list(v311_packages.values()),
        settings=settings,
    )["Core_Review_Units"]
    assert snapshot.report["review"]["P0_open"] == sum(
        row["priority"] == "P0" for row in core
    )
    with (tmp_path / "deepseek_v3_1_1_usage.csv").open(
        encoding="utf-8",
        newline="",
    ) as handle:
        provider_success = sum(
            row["api_status"] == "success" for row in csv.DictReader(handle)
        )
    usage_markdown = (
        tmp_path / "deepseek_v3_1_1_usage_report.md"
    ).read_text(encoding="utf-8")
    assert (
        snapshot.report["usage"]["provider_success_calls"]
        == provider_success
    )
    assert f"`{provider_success}`" in usage_markdown
