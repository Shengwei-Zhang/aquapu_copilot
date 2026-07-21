from pathlib import Path

import pytest
from openpyxl import load_workbook

from backend.domain.unified_extraction_schemas import Document, DocumentPackage
from backend.services.literature.unified_export import SHEETS, export_unified_review


def test_unified_export_has_review_sheets_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    package = DocumentPackage(
        package_id="UPKG-DOC",
        root_dir=tmp_path,
        document=Document(
            document_id="DOC",
            filename="doc.pdf",
            source_path="doc.pdf",
            sha256="abc",
            language="en",
            document_type="journal_article",
            page_count=1,
        ),
    )
    workbook_path = tmp_path / "review.xlsx"
    arguments = {
        "workbook_path": workbook_path,
        "report_json_path": tmp_path / "report.json",
        "report_markdown_path": tmp_path / "report.md",
    }
    export_unified_review([package], **arguments)
    workbook = load_workbook(workbook_path, read_only=True)
    assert tuple(workbook.sheetnames) == SHEETS
    with pytest.raises(FileExistsError):
        export_unified_review([package], **arguments)
