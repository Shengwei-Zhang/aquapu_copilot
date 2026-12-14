"""Synthetic PDF, DOCX, TXT, and Markdown parser adapter tests."""

from pathlib import Path

import pymupdf
from docx import Document

from backend.domain.literature_v2 import (
    BlockType,
    DocumentLanguage,
    DocumentType,
    OCRStatus,
    PageQualityConfig,
    PageQualityIssueType,
    PaginationStatus,
    ParseOptions,
    ParseStatus,
    SourceDocument,
    SourceFormat,
)
from backend.services.literature.parsers.base import sha256_file
from backend.services.literature.parsers.docx import DOCXLiteratureParser
from backend.services.literature.parsers.pdf import PDFLiteratureParser
from backend.services.literature.parsers.text import TextLiteratureParser


def test_pdf_keeps_every_page_and_marks_blank_for_ocr(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.pdf"
    document = pymupdf.open()
    english = document.new_page()
    english.insert_text(
        (72, 72),
        "Synthetic English literature page with sufficient native text. " * 3,
    )
    chinese = document.new_page()
    chinese.insert_text(
        (72, 72),
        "中文合成文献页面仅用于解析测试，不包含任何真实论文内容。" * 3,
        fontname="china-s",
    )
    document.new_page()
    columns = document.new_page(width=600, height=800)
    for row, y in enumerate((80, 150)):
        columns.insert_textbox(
            pymupdf.Rect(40, y, 250, y + 45),
            f"Left synthetic column block {row} with enough text.",
        )
        columns.insert_textbox(
            pymupdf.Rect(350, y, 560, y + 45),
            f"Right synthetic column block {row} with enough text.",
        )
    document.save(path)
    document.close()
    source = _source(path, SourceFormat.PDF, DocumentLanguage.MIXED)

    artifact = PDFLiteratureParser(
        tmp_path,
        quality_config=PageQualityConfig(minimum_native_characters=20),
    ).parse(source, options=ParseOptions())

    assert [page.page_index for page in artifact.pages] == [0, 1, 2, 3]
    assert "Synthetic English" in artifact.pages[0].native_text
    assert "中文合成文献" in artifact.pages[1].native_text
    blank = artifact.pages[2]
    assert blank.parse_status == ParseStatus.EMPTY
    assert blank.ocr_decision.required
    assert blank.ocr_decision.status == OCRStatus.REQUIRED_UNAVAILABLE
    assert blank.ocr_text is None
    assert PageQualityIssueType.EMPTY_PAGE in {issue.issue_type for issue in blank.quality_issues}
    assert artifact.pages[3].quality_metrics.likely_two_column
    assert artifact.blocks
    assert all(block.raw_text for block in artifact.blocks)
    assert all(block.cleaned_text for block in artifact.blocks)


def test_pdf_recovers_caption_bounded_formulation_cells(
    tmp_path: Path,
) -> None:
    path = tmp_path / "caption-table.pdf"
    document = pymupdf.open()
    page = document.new_page(width=600, height=800)
    page.insert_text((72, 90), "Table 1. Synthetic formulation composition.")
    headers = ("Sample", "Polyol", "Diisocyanate", "DMPA")
    for column, value in enumerate(headers):
        page.insert_text((72 + column * 110, 120), value)
    for row, values in enumerate(
        (
            ("WPU-0", "0.040", "0.108", "0.054"),
            ("WPU-1", "0.040", "0.108", "0.060"),
        )
    ):
        for column, value in enumerate(values):
            page.insert_text((72 + column * 110, 145 + row * 20), value)
    page.insert_text((72, 210), "2.2 Next Section")
    document.save(path)
    document.close()

    artifact = PDFLiteratureParser(tmp_path).parse(
        _source(path, SourceFormat.PDF, DocumentLanguage.EN),
        options=ParseOptions(),
    )
    table = next(item for item in artifact.tables if item.caption)

    assert table.caption.startswith("Table 1.")
    assert table.source_page_id
    assert table.pdf_page_index == 0
    assert table.bbox
    assert table.header_row_count >= 1
    assert table.row_count == 3
    assert table.column_count == 4
    assert all(cell.bbox for cell in table.cells)
    assert {(cell.row_index, cell.column_index) for cell in table.cells} >= {
        (1, 0),
        (1, 1),
        (2, 3),
    }


def test_three_rule_table_ignores_neighbor_column_and_caption_reference(tmp_path: Path) -> None:
    path = tmp_path / "two-column.pdf"
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=450)
        page.insert_text((72, 70), "Table 3. Measured properties")
        for y in (84, 108, 177):
            # Segments at the same y form a single continuous rule.
            page.draw_line((42, y), (135, y))
            page.draw_line((135, y), (230, y))
        values = [
            ("Sample", "Solids/%", "Size/nm"),
            ("S1", "12. 78", "43. 80"),
            ("S2", "16. 65", "39. 47"),
        ]
        for y, row in zip((101, 130, 161), values, strict=True):
            for x, value in zip((48, 110, 180), row, strict=True):
                page.insert_text((x, y), value, fontsize=9)
            page.insert_text((315, y), "Unrelated neighboring text.")
        page.insert_text((42, 210), "Table 3 shows detailed results for each sample.")
        doc.save(path)
    artifact = PDFLiteratureParser(tmp_path).parse(
        _source(path, SourceFormat.PDF), options=ParseOptions()
    )
    assert len(artifact.tables) == 1
    table = artifact.tables[0]
    assert (table.header_row_count, table.row_count, table.column_count) == (1, 3, 3)
    assert table.extraction_method == "pymupdf_ruled_text_geometry"
    cells = {(cell.row_index, cell.column_index): cell for cell in table.cells}
    assert cells[1, 1].raw_text == "12. 78"
    assert cells[1, 1].cleaned_text == "12.78"
    assert cells[2, 2].cleaned_text == "39.47"
    assert all(cell.bbox and cell.bbox[2] < 230 for cell in table.cells)


def test_pdf_cross_page_continuation_uses_stable_table_group(
    tmp_path: Path,
) -> None:
    path = tmp_path / "continued-table.pdf"
    document = pymupdf.open()
    for page_index, caption in enumerate(
        (
            "Table 3. Synthetic measurements.",
            "Table 3 (continued). Synthetic measurements.",
        )
    ):
        page = document.new_page(width=600, height=800)
        page.insert_text((72, 90), caption)
        for column, value in enumerate(("Sample", "Value", "Unit")):
            page.insert_text((72 + column * 120, 120), value)
        for column, value in enumerate((f"S-{page_index}", "1.0", "MPa")):
            page.insert_text((72 + column * 120, 145), value)
        page.insert_text((72, 200), "4. Next Section")
    document.save(path)
    document.close()

    artifact = PDFLiteratureParser(tmp_path).parse(
        _source(path, SourceFormat.PDF, DocumentLanguage.EN),
        options=ParseOptions(),
    )
    tables = [table for table in artifact.tables if table.caption]

    assert len(tables) == 2
    assert tables[0].continuation_group_id == tables[1].continuation_group_id
    assert tables[0].is_cross_page_continuation is False
    assert tables[1].is_cross_page_continuation is True


def test_docx_preserves_heading_list_and_table_cells(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.docx"
    document = Document()
    document.add_heading("Synthetic Patent Title", level=1)
    document.add_paragraph("A synthetic paragraph.")
    document.add_paragraph("Synthetic list item", style="List Bullet")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Sample"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "A"
    table.cell(1, 1).text = "1"
    document.save(path)
    source = _source(path, SourceFormat.DOCX)

    artifact = DOCXLiteratureParser(tmp_path).parse(
        source,
        options=ParseOptions(),
    )

    assert artifact.pages[0].page_index is None
    assert artifact.pages[0].pagination_status == PaginationStatus.UNAVAILABLE
    assert {block.block_type for block in artifact.blocks} >= {
        BlockType.HEADING,
        BlockType.PARAGRAPH,
        BlockType.LIST_ITEM,
        BlockType.TABLE,
    }
    assert len(artifact.tables) == 1
    assert len(artifact.tables[0].cells) == 4
    assert len({cell.cell_id for cell in artifact.tables[0].cells}) == 4
    assert artifact.tables[0].cells[-1].raw_text == "1"


def test_markdown_preserves_structure_tables_and_line_locators(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.md"
    path.write_text(
        "# Heading\n\n"
        "Setext heading\n"
        "--------------\n\n"
        "- list item\n\n"
        "| Sample | Value |\n"
        "| --- | --- |\n"
        "| A | 1 |\n\n"
        "```text\n"
        "bounded synthetic code\n"
        "```\n",
        encoding="utf-8-sig",
    )
    source = _source(path, SourceFormat.MARKDOWN)

    artifact = TextLiteratureParser(tmp_path).parse(
        source,
        options=ParseOptions(),
    )

    block_types = {block.block_type for block in artifact.blocks}
    assert block_types >= {
        BlockType.HEADING,
        BlockType.LIST_ITEM,
        BlockType.TABLE,
        BlockType.CODE_BLOCK,
    }
    assert all(block.line_start is not None for block in artifact.blocks)
    assert artifact.tables[0].row_count == 2
    assert artifact.tables[0].cells[-1].raw_text == "1"


def test_invalid_utf8_is_explicit_and_not_replaced(tmp_path: Path) -> None:
    path = tmp_path / "invalid.txt"
    path.write_bytes(b"\xff\xfe\xfa")
    source = _source(path, SourceFormat.TXT)

    artifact = TextLiteratureParser(tmp_path).parse(
        source,
        options=ParseOptions(),
    )

    assert artifact.summary.status == ParseStatus.UNSUPPORTED_ENCODING
    assert artifact.errors
    assert artifact.pages[0].native_text == ""
    assert PageQualityIssueType.UNSUPPORTED_ENCODING in {
        issue.issue_type for issue in artifact.pages[0].quality_issues
    }


def _source(
    path: Path,
    source_format: SourceFormat,
    language: DocumentLanguage = DocumentLanguage.EN,
) -> SourceDocument:
    return SourceDocument(
        document_id="UNK-12AB34CD56EF",
        original_file_name=path.name,
        relative_path=path.name,
        source_format=source_format,
        sha256=sha256_file(path),
        file_size_bytes=path.stat().st_size,
        language=language,
        document_type=DocumentType.UNKNOWN,
    )
