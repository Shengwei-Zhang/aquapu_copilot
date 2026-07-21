from pathlib import Path

from openpyxl import load_workbook

from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v3 import V3_SHEETS, export_v3


def test_v3_excel_export(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
    tmp_path: Path,
) -> None:
    packages, cells, completeness = v3_result
    workbook_path = tmp_path / "v3.xlsx"
    export_v3(
        list(packages.values()),
        workbook_path=workbook_path,
        evaluation_dir=tmp_path,
        cell_validation=cells,
        completeness=completeness,
    )
    workbook = load_workbook(workbook_path, read_only=True)
    assert tuple(workbook.sheetnames) == V3_SHEETS
    assert workbook["Table_Cells"].max_row == 467
    assert workbook["Gold_Validation"].max_row == 162
