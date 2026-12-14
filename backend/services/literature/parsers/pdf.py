"""PyMuPDF adapter producing page- and block-level V2 artifacts."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import median
from typing import Any

import pymupdf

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
from backend.services.literature.page_quality import (
    assess_page_quality,
    decide_ocr,
    parser_error_issue,
)
from backend.services.literature.parsers.base import (
    ParserBase,
    checksum_text,
    link_blocks,
    make_summary,
    stable_id,
    utc_now,
)
from backend.services.literature.parsers.ocr import (
    OCRAdapter,
    UnavailableOCRAdapter,
)
from backend.services.literature.text_normalization import normalize_text


class PDFLiteratureParser(ParserBase):
    parser_name = "pymupdf-layout"
    parser_version = "literature-pdf-parser-v2.1"
    supported_suffixes = frozenset({".pdf"})

    def __init__(
        self,
        corpus_root: Path,
        *,
        quality_config: PageQualityConfig | None = None,
        ocr_adapter: OCRAdapter | None = None,
    ) -> None:
        super().__init__(corpus_root)
        self.quality_config = quality_config or PageQualityConfig()
        self.ocr_adapter = ocr_adapter or UnavailableOCRAdapter()

    def parse(
        self,
        source: SourceDocument,
        *,
        options: ParseOptions,
    ) -> ParsedDocumentArtifact:
        started_at = utc_now()
        path = self.verify_source(source)
        pages: list[SourcePage] = []
        blocks: list[SourceBlock] = []
        tables: list[SourceTable] = []
        corrections: list[TextCorrection] = []
        warnings: list[str] = []
        errors: list[str] = []
        try:
            document = pymupdf.open(path)  # type: ignore[no-untyped-call]
        except Exception as exc:
            message = f"PDF open failed: {type(exc).__name__}: {exc}"
            errors.append(message)
            metrics, quality_issues = assess_page_quality("", self.quality_config)
            quality_issues.append(parser_error_issue(message))
            decision = decide_ocr(
                metrics,
                adapter_available=self.ocr_adapter.available,
                enabled=options.enable_ocr,
            )
            pages.append(
                SourcePage(
                    document_id=source.document_id,
                    page_index=0,
                    pagination_status=PaginationStatus.AVAILABLE,
                    selected_text_source=PageTextSource.NONE,
                    quality_metrics=metrics,
                    quality_issues=quality_issues,
                    ocr_decision=decision,
                    parse_status=ParseStatus.FAILED,
                    source_checksum=checksum_text(f"{source.sha256}:0:parser-error"),
                )
            )
            completed_at = utc_now()
            return _artifact(
                source=source,
                pages=pages,
                blocks=blocks,
                tables=tables,
                corrections=corrections,
                warnings=warnings,
                errors=errors,
                started_at=started_at,
                completed_at=completed_at,
                parser_name=self.parser_name,
                parser_version=self.parser_version,
            )

        try:
            for page_index in range(document.page_count):
                try:
                    page = document.load_page(page_index)  # type: ignore[no-untyped-call]
                    page_blocks = list(page.get_text("blocks", sort=True))
                    text_blocks = [
                        item
                        for item in page_blocks
                        if len(item) >= 7 and int(item[6]) == 0 and str(item[4]).strip()
                    ]
                    native_text = "\n".join(str(item[4]).rstrip() for item in text_blocks).strip()
                    bboxes = [
                        [float(item[0]), float(item[1]), float(item[2]), float(item[3])]
                        for item in text_blocks
                    ]
                    cleaned_text, page_corrections = normalize_text(
                        native_text,
                        document_id=source.document_id,
                        page_index=page_index,
                        normalize_full_width=options.normalize_full_width,
                    )
                    corrections.extend(page_corrections)
                    metrics, quality_issues = assess_page_quality(
                        native_text,
                        self.quality_config,
                        block_bboxes=bboxes,
                        page_width=float(page.rect.width),
                    )
                    decision = decide_ocr(
                        metrics,
                        adapter_available=self.ocr_adapter.available,
                        enabled=options.enable_ocr,
                    )
                    status = ParseStatus.PARSED if native_text else ParseStatus.EMPTY
                    source_checksum = checksum_text(f"{source.sha256}:{page_index}:{native_text}")
                    pages.append(
                        SourcePage(
                            document_id=source.document_id,
                            source_page_id=stable_id(
                                "PAGE",
                                source.document_id,
                                page_index,
                            ),
                            page_index=page_index,
                            printed_page_label=None,
                            pagination_status=PaginationStatus.AVAILABLE,
                            native_text=native_text,
                            ocr_text=None,
                            selected_text=native_text,
                            selected_text_source=(
                                PageTextSource.NATIVE if native_text else PageTextSource.NONE
                            ),
                            cleaned_text=cleaned_text,
                            width=float(page.rect.width),
                            height=float(page.rect.height),
                            native_char_count=len(native_text),
                            ocr_char_count=0,
                            quality_metrics=metrics,
                            quality_issues=quality_issues,
                            ocr_decision=decision,
                            parse_status=status,
                            source_checksum=source_checksum,
                        )
                    )
                    for block_index, item in enumerate(text_blocks):
                        raw_text = str(item[4]).strip()
                        block_id = stable_id(
                            "BLK",
                            source.document_id,
                            page_index,
                            block_index,
                        )
                        cleaned_block, block_corrections = normalize_text(
                            raw_text,
                            document_id=source.document_id,
                            page_index=page_index,
                            block_id=block_id,
                            normalize_full_width=options.normalize_full_width,
                        )
                        corrections.extend(block_corrections)
                        blocks.append(
                            SourceBlock(
                                block_id=block_id,
                                document_id=source.document_id,
                                page_index=page_index,
                                block_type=_infer_block_type(raw_text),
                                reading_order=len(blocks),
                                raw_text=raw_text,
                                cleaned_text=cleaned_block,
                                bbox=[
                                    float(item[0]),
                                    float(item[1]),
                                    float(item[2]),
                                    float(item[3]),
                                ],
                                source_text_kind=PageTextSource.NATIVE,
                                quality_issues=list(quality_issues),
                                source_checksum=checksum_text(raw_text),
                            )
                        )
                    page_tables, table_warnings = _extract_tables(
                        page=page,
                        source=source,
                        page_index=page_index,
                        text_blocks=text_blocks,
                    )
                    tables.extend(page_tables)
                    warnings.extend(table_warnings)
                except Exception as exc:
                    message = f"Page {page_index} parse failed: {type(exc).__name__}: {exc}"
                    errors.append(message)
                    metrics, quality_issues = assess_page_quality(
                        "",
                        self.quality_config,
                    )
                    quality_issues.append(parser_error_issue(message))
                    decision = decide_ocr(
                        metrics,
                        adapter_available=self.ocr_adapter.available,
                        enabled=options.enable_ocr,
                    )
                    pages.append(
                        SourcePage(
                            document_id=source.document_id,
                            page_index=page_index,
                            pagination_status=PaginationStatus.AVAILABLE,
                            selected_text_source=PageTextSource.NONE,
                            quality_metrics=metrics,
                            quality_issues=quality_issues,
                            ocr_decision=decision,
                            parse_status=ParseStatus.FAILED,
                            source_checksum=checksum_text(
                                f"{source.sha256}:{page_index}:parser-error"
                            ),
                        )
                    )
        finally:
            document.close()  # type: ignore[no-untyped-call]
        link_blocks(blocks)
        completed_at = utc_now()
        return _artifact(
            source=source,
            pages=pages,
            blocks=blocks,
            tables=tables,
            corrections=corrections,
            warnings=warnings,
            errors=errors,
            started_at=started_at,
            completed_at=completed_at,
            parser_name=self.parser_name,
            parser_version=self.parser_version,
        )


def _extract_tables(
    *,
    page: Any,
    source: SourceDocument,
    page_index: int,
    text_blocks: list[Any],
) -> tuple[list[SourceTable], list[str]]:
    tables: list[SourceTable] = []
    warnings: list[str] = []
    try:
        finder = page.find_tables()
        found_tables = finder.tables
    except (AttributeError, RuntimeError, ValueError) as exc:
        return [], [f"Page {page_index} table detection failed: {type(exc).__name__}"]
    for table_index, table in enumerate(found_tables):
        extracted = table.extract()
        rows = [["" if value is None else str(value) for value in row] for row in extracted]
        table_id = stable_id("TBL", source.document_id, page_index, table_index)
        raw_table = json.dumps(rows, ensure_ascii=False)
        table_rows = getattr(table, "rows", ())
        cells: list[SourceTableCell] = []
        width = max((len(row) for row in rows), default=0)
        for row_index, row in enumerate(rows):
            for column_index in range(width):
                value = row[column_index] if column_index < len(row) else ""
                row_boxes = table_rows[row_index].cells if row_index < len(table_rows) else ()
                bbox_value = row_boxes[column_index] if column_index < len(row_boxes) else None
                bbox = [float(item) for item in bbox_value] if bbox_value is not None else None
                cell_id = stable_id(
                    "CELL",
                    source.document_id,
                    page_index,
                    table_index,
                    row_index,
                    column_index,
                )
                cleaned, _ = normalize_text(
                    value,
                    document_id=source.document_id,
                    page_index=page_index,
                    block_id=cell_id,
                )
                cells.append(
                    SourceTableCell(
                        cell_id=cell_id,
                        table_id=table_id,
                        document_id=source.document_id,
                        page_index=page_index,
                        row_index=row_index,
                        column_index=column_index,
                        raw_text=value,
                        cleaned_text=cleaned,
                        bbox=bbox,
                        row_span=1,
                        column_span=1,
                        source_checksum=checksum_text(value),
                    )
                )
        table_bbox = getattr(table, "bbox", None)
        tables.append(
            SourceTable(
                table_id=table_id,
                document_id=source.document_id,
                page_index=page_index,
                source_page_id=stable_id("PAGE", source.document_id, page_index),
                pdf_page_index=page_index,
                cells=cells,
                row_count=len(rows),
                column_count=width,
                bbox=([float(item) for item in table_bbox] if table_bbox is not None else None),
                extraction_method="pymupdf_find_tables",
                candidate_origin="pymupdf_find_tables",
                source_checksum=checksum_text(raw_table),
            )
        )
    recovered, recovery_warnings = _recover_caption_tables(
        page=page,
        source=source,
        page_index=page_index,
        text_blocks=text_blocks,
        table_index_offset=len(tables),
        existing=tables,
    )
    tables.extend(recovered)
    warnings.extend(recovery_warnings)
    return tables, warnings


_TABLE_CAPTION = re.compile(r"^\s*(?:table|表)\s*[A-Z]?\d+", re.IGNORECASE)
_FIGURE_CAPTION = re.compile(r"^\s*(?:figure|fig\.?|图)\s*[A-Z]?\d+", re.IGNORECASE)
_SECTION_HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+)*\.?\s+\S|references\b|acknowledg|conclusions?\b)",
    re.IGNORECASE,
)


_TABLE_REFERENCE = re.compile(
    r"^\s*(?:是|为|中(?:的|可见|列出)|列出|给出|显示|表明|说明|可知|所示|shows?\b|lists?\b|"
    r"presents?\b|summari[sz]es?\b|demonstrates?\b)",
    re.IGNORECASE,
)


def _is_table_caption(text: str) -> bool:
    match = _TABLE_CAPTION.match(text)
    return bool(match and not _TABLE_REFERENCE.match(text[match.end() :]))


def _infer_block_type(text: str) -> BlockType:
    compact = " ".join(text.split())
    if _is_table_caption(compact):
        return BlockType.TABLE_CAPTION
    if _FIGURE_CAPTION.match(compact):
        return BlockType.FIGURE_CAPTION
    if _SECTION_HEADING.match(compact) and len(compact) <= 160:
        return BlockType.HEADING
    return BlockType.PARAGRAPH


def _recover_caption_tables(
    *,
    page: Any,
    source: SourceDocument,
    page_index: int,
    text_blocks: list[Any],
    table_index_offset: int,
    existing: list[SourceTable],
) -> tuple[list[SourceTable], list[str]]:
    recovered: list[SourceTable] = []
    warnings: list[str] = []
    rules: list[tuple[float, float, float]] | None = None
    for block_index, item in enumerate(text_blocks):
        caption = str(item[4]).strip()
        if not _is_table_caption(" ".join(caption.split())):
            continue
        caption_bbox = [
            float(item[0]),
            float(item[1]),
            float(item[2]),
            float(item[3]),
        ]
        end_y = float(page.rect.height)
        for following in text_blocks[block_index + 1 :]:
            following_text = " ".join(str(following[4]).strip().split())
            if _SECTION_HEADING.match(following_text) or _TABLE_CAPTION.match(following_text):
                end_y = float(following[1])
                break
        clip = [
            0.0,
            caption_bbox[3] + 1.0,
            float(page.rect.width),
            end_y - 1.0,
        ]
        caption_block_id = stable_id(
            "BLK",
            source.document_id,
            page_index,
            block_index,
        )
        table_label = _TABLE_CAPTION.match(" ".join(caption.split()))
        continuation_group_id = (
            stable_id(
                "TBLGRP",
                source.document_id,
                table_label.group(0).casefold(),
            )
            if table_label
            else None
        )
        table_index = table_index_offset + len(recovered)
        table_id = stable_id("TBL", source.document_id, page_index, table_index)
        if rules is None:
            rules = _horizontal_rules(page)
        ruled = _ruled_table_cells(page, rules, caption_bbox, source, page_index, table_index)
        table_bbox: list[float] | None
        if ruled is not None:
            cells, row_count, column_count, header_rows, table_bbox = ruled
            matching_tables = [
                table
                for table in existing
                if table.bbox
                and _bbox_overlap_ratio(table_bbox, table.bbox) > 0.8
                and _bbox_overlap_ratio(table.bbox, table_bbox) > 0.8
            ]
            if len(matching_tables) == 1:
                native = matching_tables[0]
                if not native.caption:
                    native.caption = caption
                    native.caption_bbox = caption_bbox
                    native.caption_evidence_id = _evidence_id(caption_block_id)
                    native.block_id = caption_block_id
                    native.continuation_group_id = continuation_group_id
                continue
        else:
            if clip[3] <= clip[1] or any(
                _bbox_overlap_ratio(clip, table.bbox) > 0.8 for table in existing
            ):
                continue
            words = page.get_text("words", clip=clip, sort=True)
            cells, row_count, column_count, header_rows, table_bbox = _caption_table_cells(
                words=words,
                source=source,
                page_index=page_index,
                table_index=table_index,
                table_id=table_id,
            )
        review_issues: list[str] = []
        if not cells:
            review_issues.append(
                "Physical cells could not be recovered from caption-bounded geometry."
            )
            warnings.append(f"Page {page_index} caption table requires physical-cell review.")
        raw_table = json.dumps(
            [
                {
                    "row": cell.row_index,
                    "column": cell.column_index,
                    "text": cell.raw_text,
                }
                for cell in cells
            ],
            ensure_ascii=False,
        )
        recovered.append(
            SourceTable(
                table_id=table_id,
                document_id=source.document_id,
                page_index=page_index,
                source_page_id=stable_id("PAGE", source.document_id, page_index),
                pdf_page_index=page_index,
                block_id=caption_block_id,
                caption=caption,
                caption_bbox=caption_bbox,
                caption_evidence_id=_evidence_id(caption_block_id),
                cells=cells,
                row_count=row_count,
                column_count=column_count,
                bbox=table_bbox or clip,
                header_row_count=header_rows,
                continuation_group_id=continuation_group_id,
                is_cross_page_continuation=("continued" in caption.casefold() or "续表" in caption),
                candidate_origin="caption_bounded_text_geometry",
                review_issues=review_issues,
                extraction_method=(
                    "pymupdf_ruled_text_geometry" if ruled else "pymupdf_words_caption_bounded"
                ),
                source_checksum=checksum_text(raw_table or caption),
            )
        )
    return recovered, warnings


def _horizontal_rules(page: Any) -> list[tuple[float, float, float]]:
    """Merge touching segments on one baseline while keeping adjacent columns separate."""
    by_y: dict[float, list[tuple[float, float]]] = defaultdict(list)
    for drawing in page.get_drawings():
        for item in drawing["items"]:
            if item[0] != "l":
                continue
            start, end = item[1:3]
            if abs(start.y - end.y) <= 0.25:
                by_y[round(start.y, 1)].append((min(start.x, end.x), max(start.x, end.x)))
    rules: list[tuple[float, float, float]] = []
    for y, segments in sorted(by_y.items()):
        left, right = sorted(segments)[0]
        for x0, x1 in sorted(segments)[1:]:
            if x0 > right + 1:
                rules.append((y, left, right))
                left, right = x0, x1
            else:
                right = max(right, x1)
        rules.append((y, left, right))
    return rules


def _ruled_table_cells(
    page: Any,
    rules: list[tuple[float, float, float]],
    caption: list[float],
    source: SourceDocument,
    page_index: int,
    table_index: int,
) -> tuple[list[SourceTableCell], int, int, int, list[float]] | None:
    """Recover a three-rule table from its own column and native glyph positions."""
    center = (caption[0] + caption[2]) / 2
    for top, left, right in rules:
        if not (caption[3] <= top <= caption[3] + 45 and left < center < right):
            continue
        matching = [
            y for y, x0, x1 in rules if y > top and abs(x0 - left) < 2 and abs(x1 - right) < 2
        ]
        if len(matching) < 2 or matching[0] - top > 50:
            continue
        header_end, bottom = matching[:2]
        bounds = [left, top, right, bottom]
        body_words = page.get_text("words", clip=(left, header_end, right, bottom), sort=True)
        body = [_word_phrases(row) for row in _word_rows(body_words)]
        if len(body) < 2:
            # Repeated full-width borders may be ordinary row dividers in a grid.
            # Leave those tables to the native table finder.
            continue
        if len(body[0]) < 3 or any(len(row) != len(body[0]) for row in body):
            return [], 0, 0, 0, bounds
        anchors = [
            median((cell[0] + cell[2]) / 2 for cell in column) for column in zip(*body, strict=True)
        ]
        # Every observed body cell must fit in its own column's band.
        borders = [left, *((a + b) / 2 for a, b in zip(anchors, anchors[1:], strict=False)), right]
        if any(
            cell[0] < borders[col] - 1 or cell[2] > borders[col + 1] + 1
            for row in body
            for col, cell in enumerate(row)
        ):
            return [], 0, 0, 0, bounds
        # A partial rule underneath a grouped header marks which columns share its unit.
        partials = [
            (y, first, last)
            for y, first, last in rules
            if top < y < header_end and left <= first < last <= right
        ]
        header_words = page.get_text("words", clip=(left, top, right, header_end), sort=True)
        buckets: dict[tuple[int, int, int, int], list[Any]] = defaultdict(list)
        height = 2 if partials else 1
        for word in header_words:
            x = (word[0] + word[2]) / 2
            col = min(range(len(anchors)), key=lambda j: abs(x - anchors[j]))
            key = (0, col, height, 1)
            for y, first, last in partials:
                covered = [j for j, anchor in enumerate(anchors) if first <= anchor <= last]
                if col in covered:
                    key = (
                        (0, covered[0], 1, len(covered))
                        if (word[1] + word[3]) / 2 < y
                        else (1, col, 1, 1)
                    )
                    break
            buckets[key].append(word)
        if not header_words:
            continue
        for row_index, row in enumerate(body, start=height):
            for col, cell in enumerate(row):
                buckets[row_index, col, 1, 1].append(cell)
        cells: list[SourceTableCell] = []
        table_id = stable_id("TBL", source.document_id, page_index, table_index)
        for (ri, col, row_span, col_span), words in sorted(buckets.items()):
            raw = " ".join(str(word[4]) for word in words)
            clean, _ = normalize_text(raw, document_id=source.document_id, page_index=page_index)
            if re.fullmatch(r"[+-]?\d+\.\s+\d+", clean):
                clean = re.sub(r"\.\s+", ".", clean)
            cells.append(
                SourceTableCell(
                    cell_id=stable_id("CELL", source.document_id, page_index, table_index, ri, col),
                    table_id=table_id,
                    document_id=source.document_id,
                    page_index=page_index,
                    row_index=ri,
                    column_index=col,
                    row_span=row_span,
                    column_span=col_span,
                    raw_text=raw,
                    cleaned_text=clean,
                    source_checksum=checksum_text(raw),
                    bbox=[
                        min(w[0] for w in words),
                        min(w[1] for w in words),
                        max(w[2] for w in words),
                        max(w[3] for w in words),
                    ],
                )
            )
        return cells, len(body) + height, len(anchors), height, [left, top, right, bottom]
    return None


def _word_rows(words: list[Any]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for word in words:
        if not rows or abs(float(word[1]) - float(rows[-1][0][1])) > 2.5:
            rows.append([word])
        else:
            rows[-1].append(word)
    return rows


def _caption_table_cells(
    *,
    words: list[Any],
    source: SourceDocument,
    page_index: int,
    table_index: int,
    table_id: str,
) -> tuple[list[SourceTableCell], int, int, int, list[float] | None]:
    rows = _word_rows(words)
    phrases = [_word_phrases(row) for row in rows]
    if not phrases:
        return [], 0, 0, 0, None
    richest_index = max(range(len(phrases)), key=lambda index: len(phrases[index]))
    anchors = [(float(phrase[0]) + float(phrase[2])) / 2 for phrase in phrases[richest_index]]
    end_index = len(rows)
    for index in range(richest_index + 1, len(rows)):
        aligned = sum(
            min(abs((float(phrase[0]) + float(phrase[2])) / 2 - anchor) for anchor in anchors)
            <= 35.0
            for phrase in phrases[index]
        )
        if float(rows[index][0][1]) - float(rows[index - 1][0][1]) > 18.0 and aligned < max(
            2, len(anchors) // 2
        ):
            end_index = index
            break
    rows = rows[:end_index]
    phrases = phrases[:end_index]
    if len(anchors) < 3:
        return [], len(rows), len(anchors), richest_index, None
    cells: list[SourceTableCell] = []
    all_boxes: list[list[float]] = []
    for row_index, row_phrases in enumerate(phrases):
        occupied: set[int] = set()
        for phrase_index, phrase in enumerate(row_phrases):
            center = (float(phrase[0]) + float(phrase[2])) / 2
            column_index = min(
                range(len(anchors)),
                key=lambda index: abs(anchors[index] - center),
            )
            while column_index in occupied and column_index + 1 < len(anchors):
                column_index += 1
            occupied.add(column_index)
            value = str(phrase[4])
            bbox = [float(phrase[index]) for index in range(4)]
            all_boxes.append(bbox)
            row_span = 1
            column_span = 1
            if (
                row_index < richest_index
                and len(row_phrases) == 1
                and 0 < column_index < len(anchors) - 1
            ):
                column_index = 1
                column_span = max(1, len(anchors) - 2)
            elif row_index < richest_index and column_index in {0, len(anchors) - 1}:
                row_span = max(1, richest_index - row_index)
            cleaned, _ = normalize_text(
                value,
                document_id=source.document_id,
                page_index=page_index,
            )
            cells.append(
                SourceTableCell(
                    cell_id=stable_id(
                        "CELL",
                        source.document_id,
                        page_index,
                        table_index,
                        row_index,
                        phrase_index,
                    ),
                    table_id=table_id,
                    document_id=source.document_id,
                    page_index=page_index,
                    row_index=row_index,
                    column_index=column_index,
                    raw_text=value,
                    cleaned_text=cleaned,
                    bbox=bbox,
                    row_span=row_span,
                    column_span=column_span,
                    source_checksum=checksum_text(value),
                )
            )
    table_bbox = [
        min(box[0] for box in all_boxes),
        min(box[1] for box in all_boxes),
        max(box[2] for box in all_boxes),
        max(box[3] for box in all_boxes),
    ]
    return cells, len(rows), len(anchors), max(1, richest_index), table_bbox


def _word_phrases(words: list[Any]) -> list[tuple[float, float, float, float, str]]:
    ordered = sorted(words, key=lambda word: float(word[0]))
    phrases: list[list[Any]] = []
    for word in ordered:
        if not phrases or float(word[0]) - float(phrases[-1][-1][2]) > 8.0:
            phrases.append([word])
        else:
            phrases[-1].append(word)
    return [
        (
            min(float(word[0]) for word in phrase),
            min(float(word[1]) for word in phrase),
            max(float(word[2]) for word in phrase),
            max(float(word[3]) for word in phrase),
            " ".join(str(word[4]) for word in phrase),
        )
        for phrase in phrases
    ]


def _bbox_overlap_ratio(left: list[float], right: list[float] | None) -> float:
    if right is None:
        return 0.0
    x0 = max(left[0], right[0])
    y0 = max(left[1], right[1])
    x1 = min(left[2], right[2])
    y1 = min(left[3], right[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    intersection = (x1 - x0) * (y1 - y0)
    area = max(1.0, (left[2] - left[0]) * (left[3] - left[1]))
    return intersection / area


def _evidence_id(source_id: str) -> str:
    import hashlib

    return f"EVD-{hashlib.sha256(source_id.encode()).hexdigest()[:20].upper()}"


def _artifact(
    *,
    source: SourceDocument,
    pages: list[SourcePage],
    blocks: list[SourceBlock],
    tables: list[SourceTable],
    corrections: list[TextCorrection],
    warnings: list[str],
    errors: list[str],
    started_at: datetime,
    completed_at: datetime,
    parser_name: str,
    parser_version: str,
) -> ParsedDocumentArtifact:
    if all(page.parse_status == ParseStatus.FAILED for page in pages):
        status = ParseStatus.FAILED
    elif all(page.parse_status == ParseStatus.EMPTY for page in pages):
        status = ParseStatus.EMPTY
    elif any(page.parse_status != ParseStatus.PARSED for page in pages):
        status = ParseStatus.PARTIAL
    else:
        status = ParseStatus.PARSED
    summary = make_summary(
        source=source,
        parser_name=parser_name,
        parser_version=parser_version,
        status=status,
        started_at=started_at,
        completed_at=completed_at,
        page_count=len(pages),
        block_count=len(blocks),
        table_count=len(tables),
        correction_count=len(corrections),
        ocr_required_page_count=sum(page.ocr_decision.required for page in pages),
        failed_page_count=sum(page.parse_status == ParseStatus.FAILED for page in pages),
    )
    return ParsedDocumentArtifact(
        source_document=source,
        profile=DocumentProfile(
            document_id=source.document_id,
            document_type=source.document_type,
            language=source.language,
            page_count=len(pages),
            source_hash=source.sha256,
        ),
        pages=pages,
        blocks=blocks,
        tables=tables,
        corrections=corrections,
        summary=summary,
        warnings=warnings,
        errors=errors,
        parser_version=parser_version,
    )
