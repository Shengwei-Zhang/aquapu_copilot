from pathlib import Path

from openpyxl import load_workbook

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v31 import V31_SHEETS, export_v31


def test_v31_excel_export(
    v31_result: tuple[
        dict[str, DocumentPackage],
        dict[str, list[dict[str, object]]],
    ],
    tmp_path: Path,
) -> None:
    packages, validations = v31_result
    workbook_path = tmp_path / "review_v3_1.xlsx"
    report = export_v31(
        list(packages.values()),
        workbook_path=workbook_path,
        evaluation_dir=tmp_path,
        validations=validations,
    )
    workbook = load_workbook(workbook_path, read_only=True)
    assert tuple(workbook.sheetnames) == V31_SHEETS
    assert workbook["Reaction_Schemes"].max_row == 4
    assert workbook["Visual_Observations"].max_row == 7
    assert report["acceptance"]["pilot_machine_ready"] is True
    assert report["acceptance"]["overall_acceptance"] is False
