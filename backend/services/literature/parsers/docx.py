"""DOCX adapter preserving paragraph order, styles, lists, and table cells."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

from docx import Document as open_docx
from docx.document import Document as DocumentObject
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

from backend.domain.literature_v2 import (
    BlockType,
    DocumentProfile,
    PageQualityConfig,
    PageTextSource,
    PaginationStatus,
    ParsedDocumentArtifact,
    ParseOptions,
    ParseStatus,
    SourceBlock,
    SourceDocument,
    SourcePage,
    SourceTable,
    SourceTableCell,
    TextCorrection,
)
from backend.services.literature.page_quality import assess_page_quality, decide_ocr
from backend.services.literature.parsers.base import (
    ParserBase,
    checksum_text,
    link_blocks,
    make_summary,
    stable_id,
    utc_now,
)
from backend.services.literature.text_normalization import normalize_text


class DOCXLiteratureParser(ParserBase):
    parser_name = "python-docx-structured"
    parser_version = "literature-docx-parser-v1"
    supported_suffixes = frozenset({".docx"})

    def __init__(
        self,
        corpus_root: Path,
        *,
        quality_config: PageQualityConfig | None = None,
    ) -> None:
        super().__init__(corpus_root)
        self.quality_config = quality_config or PageQualityConfig()

    def parse(
        self,
        source: SourceDocument,
        *,
        options: ParseOptions,
    ) -> ParsedDocumentArtifact:
        started_at = utc_now()
        path = self.verify_source(source)
        document = open_docx(str(path))
        blocks: list[SourceBlock] = []
        tables: list[SourceTable] = []
        corrections: list[TextCorrection] = []
        text_parts: list[str] = []
        table_index = 0
        for item in _iter_blocks(document):
            if isinstance(item, Paragraph):
                raw_text = item.text.strip()
                if not raw_text:
                    continue
                block_id = stable_id("BLK", source.document_id, "docx", len(blocks))
                cleaned_text, item_corrections = normalize_text(
                    raw_text,
                    document_id=source.document_id,
                    page_index=None,
                    block_id=block_id,
                    normalize_full_width=options.normalize_full_width,
                )
                corrections.extend(item_corrections)
                style_name = item.style.name if item.style is not None else None
                block_type = _paragraph_type(style_name)
                blocks.append(
                    SourceBlock(
                        block_id=block_id,
                        document_id=source.document_id,
                        page_index=None,
                        block_type=block_type,
                        reading_order=len(blocks),
                        raw_text=raw_text,
                        cleaned_text=cleaned_text,
                        source_text_kind=PageTextSource.NATIVE,
                        source_checksum=checksum_text(raw_text),
                        style_name=style_name,
                    )
                )
                text_parts.append(raw_text)
                continue
            table_id = stable_id("TBL", source.document_id, "docx", table_index)
            source_table = _convert_table(
                item,
                source=source,
                table_id=table_id,
                table_index=table_index,
            )
            tables.append(source_table)
            raw_table = "\n".join("\t".join(cell.text for cell in row.cells) for row in item.rows)
            block_id = stable_id("BLK", source.document_id, "docx-table", table_index)
            cleaned_table, table_corrections = normalize_text(
                raw_table,
                document_id=source.document_id,
                page_index=None,
                block_id=block_id,
                normalize_full_width=options.normalize_full_width,
            )
            corrections.extend(table_corrections)
            source_table.block_id = block_id
            blocks.append(
                SourceBlock(
                    block_id=block_id,
                    document_id=source.document_id,
                    page_index=None,
                    block_type=BlockType.TABLE,
                    reading_order=len(blocks),
                    raw_text=raw_table,
                    cleaned_text=cleaned_table,
                    source_text_kind=PageTextSource.NATIVE,
                    source_checksum=checksum_text(raw_table),
                    style_name="DOCX Table",
                )
            )
            text_parts.append(raw_table)
            table_index += 1
        link_blocks(blocks)
        native_text = "\n\n".join(part for part in text_parts if part)
        cleaned_text, page_corrections = normalize_text(
            native_text,
            document_id=source.document_id,
            page_index=None,
            normalize_full_width=options.normalize_full_width,
        )
        corrections.extend(page_corrections)
        metrics, issues = assess_page_quality(native_text, self.quality_config)
        decision = decide_ocr(metrics, adapter_available=False, enabled=False)
        page = SourcePage(
            document_id=source.document_id,
            page_index=None,
            pagination_status=PaginationStatus.UNAVAILABLE,
            native_text=native_text,
            selected_text=native_text,
            selected_text_source=(PageTextSource.NATIVE if native_text else PageTextSource.NONE),
            cleaned_text=cleaned_text,
            native_char_count=len(native_text),
            quality_metrics=metrics,
            quality_issues=issues,
            ocr_decision=decision,
            parse_status=ParseStatus.PARSED if native_text else ParseStatus.EMPTY,
            source_checksum=checksum_text(f"{source.sha256}:docx:{native_text}"),
        )
        completed_at = utc_now()
        summary = make_summary(
            source=source,
            parser_name=self.parser_name,
            parser_version=self.parser_version,
            status=page.parse_status,
            started_at=started_at,
            completed_at=completed_at,
            page_count=1,
            block_count=len(blocks),
            table_count=len(tables),
            correction_count=len(corrections),
            ocr_required_page_count=int(decision.required),
            failed_page_count=0,
        )
        return ParsedDocumentArtifact(
            source_document=source,
            profile=DocumentProfile(
                document_id=source.document_id,
                document_type=source.document_type,
                language=source.language,
                page_count=0,
                source_hash=source.sha256,
            ),
            pages=[page],
            blocks=blocks,
            tables=tables,
            corrections=corrections,
            summary=summary,
            warnings=["DOCX pagination is unavailable; page_index is null."],
            parser_version=self.parser_version,
        )


def _iter_blocks(document: DocumentObject) -> Iterator[Paragraph | Table]:
    for child in document.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, document)
        elif isinstance(child, CT_Tbl):
            yield Table(child, document)


def _paragraph_type(style_name: str | None) -> BlockType:
    folded = (style_name or "").casefold()
    if folded.startswith("heading") or "title" in folded:
        return BlockType.HEADING
    if "list" in folded:
        return BlockType.LIST_ITEM
    return BlockType.PARAGRAPH


def _convert_table(
    table: Table,
    *,
    source: SourceDocument,
    table_id: str,
    table_index: int,
) -> SourceTable:
    cells: list[SourceTableCell] = []
    width = max((len(row.cells) for row in table.rows), default=0)
    positions: dict[int, list[tuple[int, int]]] = {}
    cells_by_identity: dict[int, Any] = {}
    for row_index, row in enumerate(table.rows):
        for column_index, cell in enumerate(row.cells):
            identity = id(cell._tc)
            positions.setdefault(identity, []).append((row_index, column_index))
            cells_by_identity[identity] = cell
    for identity, occupied in positions.items():
        row_index = min(row for row, _ in occupied)
        column_index = min(column for _, column in occupied)
        raw_text = cells_by_identity[identity].text
        cleaned_text, _ = normalize_text(
            raw_text,
            document_id=source.document_id,
            page_index=None,
        )
        cell_id = stable_id(
            "CELL",
            source.document_id,
            "docx",
            table_index,
            row_index,
            column_index,
        )
        cells.append(
            SourceTableCell(
                cell_id=cell_id,
                table_id=table_id,
                document_id=source.document_id,
                page_index=None,
                row_index=row_index,
                column_index=column_index,
                raw_text=raw_text,
                cleaned_text=cleaned_text,
                row_span=len({row for row, _ in occupied}),
                column_span=len({column for _, column in occupied}),
                source_checksum=checksum_text(raw_text),
            )
        )
    raw_table = "\n".join("\t".join(cell.text for cell in row.cells) for row in table.rows)
    return SourceTable(
        table_id=table_id,
        document_id=source.document_id,
        page_index=None,
        cells=cells,
        row_count=len(table.rows),
        column_count=width,
        header_row_count=_header_row_count(cells, len(table.rows)),
        candidate_origin="docx_native_table",
        extraction_method="python-docx-table",
        source_checksum=checksum_text(raw_table),
    )


def _header_row_count(
    cells: list[SourceTableCell],
    row_count: int,
) -> int:
    count = 0
    for row_index in range(min(3, row_count)):
        values = [
            cell.raw_text
            for cell in cells
            if cell.row_index == row_index
        ]
        if row_index > 0 and any(
            any(character.isdigit() for character in value)
            for value in values
        ):
            break
        count += 1
    return max(1, count)
