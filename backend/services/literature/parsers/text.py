"""Strict UTF-8 TXT and structure-aware Markdown parser adapters."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path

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
    SourceFormat,
    SourcePage,
    SourceTable,
    SourceTableCell,
    TextCorrection,
)
from backend.services.literature.page_quality import (
    assess_page_quality,
    decide_ocr,
    unsupported_encoding_issue,
)
from backend.services.literature.parsers.base import (
    ParserBase,
    checksum_text,
    link_blocks,
    make_summary,
    stable_id,
    utc_now,
)
from backend.services.literature.text_normalization import normalize_text

_ATX_HEADING = re.compile(r"^\s{0,3}#{1,6}\s+\S")
_SETEXT_UNDERLINE = re.compile(r"^\s*(?:=+|-+)\s*$")
_LIST_ITEM = re.compile(r"^\s*(?:[-+*]|\d+[.)])\s+\S")
_TABLE_DELIMITER = re.compile(r"^\s*\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)+\|?\s*$")
_FENCE = re.compile(r"^\s*(`{3,}|~{3,})")


class TextLiteratureParser(ParserBase):
    parser_name = "strict-utf8-text"
    parser_version = "literature-text-parser-v1"
    supported_suffixes = frozenset({".txt", ".md", ".markdown"})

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
        try:
            native_text = path.read_bytes().decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            return self._encoding_error(source, started_at, exc)
        if source.source_format == SourceFormat.MARKDOWN:
            blocks, tables, corrections = _parse_markdown(
                native_text,
                source=source,
                options=options,
            )
        else:
            blocks, corrections = _parse_plain_text(
                native_text,
                source=source,
                options=options,
            )
            tables = []
        link_blocks(blocks)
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
            pagination_status=PaginationStatus.LOGICAL,
            native_text=native_text,
            selected_text=native_text,
            selected_text_source=(
                PageTextSource.NATIVE if native_text.strip() else PageTextSource.NONE
            ),
            cleaned_text=cleaned_text,
            native_char_count=len(native_text.strip()),
            quality_metrics=metrics,
            quality_issues=issues,
            ocr_decision=decision,
            parse_status=ParseStatus.PARSED if native_text.strip() else ParseStatus.EMPTY,
            source_checksum=checksum_text(f"{source.sha256}:text:{native_text}"),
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
            warnings=[
                "Text formats use logical line locators; physical pagination is unavailable."
            ],
            parser_version=self.parser_version,
        )

    def _encoding_error(
        self,
        source: SourceDocument,
        started_at: datetime,
        exc: UnicodeDecodeError,
    ) -> ParsedDocumentArtifact:
        message = f"UTF-8 decoding failed at byte {exc.start}: {exc.reason}"
        metrics, issues = assess_page_quality("", self.quality_config)
        issues.append(unsupported_encoding_issue(message))
        decision = decide_ocr(metrics, adapter_available=False, enabled=False)
        page = SourcePage(
            document_id=source.document_id,
            page_index=None,
            pagination_status=PaginationStatus.LOGICAL,
            selected_text_source=PageTextSource.NONE,
            quality_metrics=metrics,
            quality_issues=issues,
            ocr_decision=decision,
            parse_status=ParseStatus.UNSUPPORTED_ENCODING,
            source_checksum=checksum_text(f"{source.sha256}:unsupported-encoding"),
        )
        completed_at = utc_now()
        summary = make_summary(
            source=source,
            parser_name=self.parser_name,
            parser_version=self.parser_version,
            status=ParseStatus.UNSUPPORTED_ENCODING,
            started_at=started_at,
            completed_at=completed_at,
            page_count=1,
            block_count=0,
            table_count=0,
            correction_count=0,
            ocr_required_page_count=0,
            failed_page_count=1,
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
            blocks=[],
            tables=[],
            corrections=[],
            summary=summary,
            errors=[message],
            parser_version=self.parser_version,
        )


def _parse_plain_text(
    text: str,
    *,
    source: SourceDocument,
    options: ParseOptions,
) -> tuple[list[SourceBlock], list[TextCorrection]]:
    blocks: list[SourceBlock] = []
    corrections: list[TextCorrection] = []
    lines = text.splitlines()
    start = 0
    while start < len(lines):
        if not lines[start].strip():
            start += 1
            continue
        end = start
        while end + 1 < len(lines) and lines[end + 1].strip():
            end += 1
        raw = "\n".join(lines[start : end + 1])
        block, item_corrections = _block(
            source=source,
            block_type=BlockType.PARAGRAPH,
            raw=raw,
            line_start=start + 1,
            line_end=end + 1,
            reading_order=len(blocks),
            options=options,
        )
        blocks.append(block)
        corrections.extend(item_corrections)
        start = end + 1
    return blocks, corrections


def _parse_markdown(
    text: str,
    *,
    source: SourceDocument,
    options: ParseOptions,
) -> tuple[list[SourceBlock], list[SourceTable], list[TextCorrection]]:
    blocks: list[SourceBlock] = []
    tables: list[SourceTable] = []
    corrections: list[TextCorrection] = []
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if not line.strip():
            index += 1
            continue
        fence = _FENCE.match(line)
        if fence:
            marker = fence.group(1)[0]
            end = index + 1
            while end < len(lines) and not re.match(rf"^\s*{re.escape(marker)}{{3,}}", lines[end]):
                end += 1
            if end < len(lines):
                end += 1
            raw = "\n".join(lines[index:end])
            block, item_corrections = _block(
                source=source,
                block_type=BlockType.CODE_BLOCK,
                raw=raw,
                line_start=index + 1,
                line_end=end,
                reading_order=len(blocks),
                options=options,
            )
            blocks.append(block)
            corrections.extend(item_corrections)
            index = end
            continue
        if index + 1 < len(lines) and line.strip() and _SETEXT_UNDERLINE.match(lines[index + 1]):
            raw = "\n".join(lines[index : index + 2])
            block, item_corrections = _block(
                source=source,
                block_type=BlockType.HEADING,
                raw=raw,
                line_start=index + 1,
                line_end=index + 2,
                reading_order=len(blocks),
                options=options,
            )
            blocks.append(block)
            corrections.extend(item_corrections)
            index += 2
            continue
        if _ATX_HEADING.match(line):
            block, item_corrections = _block(
                source=source,
                block_type=BlockType.HEADING,
                raw=line,
                line_start=index + 1,
                line_end=index + 1,
                reading_order=len(blocks),
                options=options,
            )
            blocks.append(block)
            corrections.extend(item_corrections)
            index += 1
            continue
        if index + 1 < len(lines) and "|" in line and _TABLE_DELIMITER.match(lines[index + 1]):
            end = index + 2
            while end < len(lines) and "|" in lines[end] and lines[end].strip():
                end += 1
            raw_lines = lines[index:end]
            raw = "\n".join(raw_lines)
            block, item_corrections = _block(
                source=source,
                block_type=BlockType.TABLE,
                raw=raw,
                line_start=index + 1,
                line_end=end,
                reading_order=len(blocks),
                options=options,
            )
            blocks.append(block)
            corrections.extend(item_corrections)
            tables.append(
                _markdown_table(
                    raw_lines,
                    source=source,
                    table_index=len(tables),
                    block_id=block.block_id,
                )
            )
            index = end
            continue
        if _LIST_ITEM.match(line):
            block, item_corrections = _block(
                source=source,
                block_type=BlockType.LIST_ITEM,
                raw=line,
                line_start=index + 1,
                line_end=index + 1,
                reading_order=len(blocks),
                options=options,
            )
            blocks.append(block)
            corrections.extend(item_corrections)
            index += 1
            continue
        end = index + 1
        while end < len(lines) and lines[end].strip() and not _starts_structure(lines, end):
            end += 1
        raw = "\n".join(lines[index:end])
        block, item_corrections = _block(
            source=source,
            block_type=BlockType.PARAGRAPH,
            raw=raw,
            line_start=index + 1,
            line_end=end,
            reading_order=len(blocks),
            options=options,
        )
        blocks.append(block)
        corrections.extend(item_corrections)
        index = end
    return blocks, tables, corrections


def _starts_structure(lines: list[str], index: int) -> bool:
    line = lines[index]
    return bool(
        _FENCE.match(line)
        or _ATX_HEADING.match(line)
        or _LIST_ITEM.match(line)
        or (
            index + 1 < len(lines)
            and (
                _SETEXT_UNDERLINE.match(lines[index + 1])
                or ("|" in line and _TABLE_DELIMITER.match(lines[index + 1]))
            )
        )
    )


def _block(
    *,
    source: SourceDocument,
    block_type: BlockType,
    raw: str,
    line_start: int,
    line_end: int,
    reading_order: int,
    options: ParseOptions,
) -> tuple[SourceBlock, list[TextCorrection]]:
    block_id = stable_id(
        "BLK",
        source.document_id,
        "lines",
        line_start,
        line_end,
        block_type.value,
    )
    cleaned, corrections = normalize_text(
        raw,
        document_id=source.document_id,
        page_index=None,
        block_id=block_id,
        normalize_full_width=options.normalize_full_width,
    )
    return (
        SourceBlock(
            block_id=block_id,
            document_id=source.document_id,
            page_index=None,
            block_type=block_type,
            reading_order=reading_order,
            raw_text=raw,
            cleaned_text=cleaned,
            source_text_kind=PageTextSource.NATIVE,
            source_checksum=checksum_text(raw),
            line_start=line_start,
            line_end=line_end,
        ),
        list(corrections),
    )


def _markdown_table(
    lines: list[str],
    *,
    source: SourceDocument,
    table_index: int,
    block_id: str,
) -> SourceTable:
    data_lines = [lines[0], *lines[2:]]
    rows = [_split_table_row(line) for line in data_lines]
    width = max((len(row) for row in rows), default=0)
    table_id = stable_id("TBL", source.document_id, "markdown", table_index)
    cells: list[SourceTableCell] = []
    for row_index, row in enumerate(rows):
        for column_index in range(width):
            raw = row[column_index] if column_index < len(row) else ""
            cell_id = stable_id(
                "CELL",
                source.document_id,
                "markdown",
                table_index,
                row_index,
                column_index,
            )
            cleaned, _ = normalize_text(
                raw,
                document_id=source.document_id,
                page_index=None,
                block_id=cell_id,
            )
            cells.append(
                SourceTableCell(
                    cell_id=cell_id,
                    table_id=table_id,
                    document_id=source.document_id,
                    page_index=None,
                    row_index=row_index,
                    column_index=column_index,
                    raw_text=raw,
                    cleaned_text=cleaned,
                    source_checksum=checksum_text(raw),
                )
            )
    return SourceTable(
        table_id=table_id,
        document_id=source.document_id,
        page_index=None,
        block_id=block_id,
        cells=cells,
        row_count=len(rows),
        column_count=width,
        header_row_count=1,
        candidate_origin="markdown_native_table",
        extraction_method="markdown_table",
        source_checksum=checksum_text("\n".join(lines)),
    )


def _split_table_row(line: str) -> list[str]:
    return [value.strip() for value in line.strip().strip("|").split("|")]
