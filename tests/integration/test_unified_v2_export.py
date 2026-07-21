from pathlib import Path

from openpyxl import load_workbook

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v2 import V2_SHEETS, export_v2


def test_v2_export_contains_all_review_registries(
    v2_packages: dict[str, DocumentPackage],
    tmp_path: Path,
) -> None:
    workbook_path = tmp_path / "review_v2.xlsx"
    report = export_v2(
        list(v2_packages.values()),
        workbook_path=workbook_path,
        report_json_path=tmp_path / "report.json",
        report_markdown_path=tmp_path / "report.md",
        diff_path=tmp_path / "diff.csv",
    )
    workbook = load_workbook(workbook_path, read_only=True)
    assert tuple(workbook.sheetnames) == V2_SHEETS
    assert workbook["Tables"].max_row == 19
    assert workbook["Review_Decisions"].max_row > 1
    assert report["all_acceptance_checks_passed"] is True
