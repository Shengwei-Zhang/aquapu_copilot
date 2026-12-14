"""Deterministic structure-aware chunk construction for Literature V2."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from collections.abc import Sequence
from typing import TypedDict

from backend.domain.literature_v2 import (
    BlockType,
    ChunkSourceSpan,
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionRole,
    SourceBlock,
    SourceTable,
    SourceTableCell,
    Stage2ChunkingConfig,
    StructureAwareChunk,
    TableCandidateType,
    TableCellProvenance,
    TablePurpose,
    TableSemanticClassification,
)
from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    EvidenceLocatorType,
)

RELATION_STATEMENTS = (
    "prepared similarly to",
    "the same procedure was used except",
    "其余同实施例",
    "按上述方法制备",
    "其余条件相同",
)


class ChunkUnit(TypedDict):
    text: str
    roles: list[SectionRole]
    page_ids: list[str]
    block_ids: list[str]
    table_ids: list[str]
    cell_ids: list[str]
    table_cells: list[TableCellProvenance]
    spans: list[ChunkSourceSpan]
    relation: bool


class LogicalBlockSpan(TypedDict):
    block: SourceBlock
    text: str
    character_start: int
    character_end: int
    roles: list[SectionRole]


def evidence_id_for_source(source_id: str) -> str:
    return f"EVD-{hashlib.sha256(source_id.encode()).hexdigest()[:20].upper()}"


def build_structure_aware_chunks(
    artifact: ParsedDocumentArtifact,
    section_map: list[SectionMapEntry],
    config: Stage2ChunkingConfig,
    table_semantics: list[TableSemanticClassification] | None = None,
) -> list[StructureAwareChunk]:
    """Chunk blocks and tables while retaining all source-object provenance."""

    role_by_block: dict[str, list[SectionRole]] = defaultdict(list)
    for section in section_map:
        for block_id in section.source_block_ids:
            role_by_block[block_id].append(section.role)

    units: list[ChunkUnit] = []
    current_blocks: list[LogicalBlockSpan] = []
    current_tokens = 0
    for block in sorted(artifact.blocks, key=lambda item: item.reading_order):
        logical_spans = _logical_block_spans(
            block,
            role_by_block.get(block.block_id, [SectionRole.AMBIGUOUS]),
        )
        for logical in logical_spans:
            text = logical["text"].strip()
            if not text:
                continue
            tokens = estimate_tokens(text)
            previous_roles = current_blocks[-1]["roles"] if current_blocks else []
            semantic_boundary = bool(current_blocks) and _requires_role_boundary(
                previous_roles,
                logical["roles"],
            )
            natural_boundary = block.block_type in {
                BlockType.HEADING,
                BlockType.EXAMPLE,
                BlockType.COMPARATIVE_EXAMPLE,
                BlockType.PREPARATION_EXAMPLE,
                BlockType.TABLE_CAPTION,
                BlockType.FIGURE_CAPTION,
            }
            token_boundary = bool(current_blocks) and (
                current_tokens + tokens > config.max_tokens
                or (
                    current_tokens + tokens > config.target_tokens
                    and current_tokens >= config.short_block_merge_tokens
                )
            )
            if current_blocks and (natural_boundary or semantic_boundary or token_boundary):
                units.append(_block_unit(current_blocks))
                if token_boundary and not natural_boundary and not semantic_boundary:
                    current_blocks = _overlap_blocks(
                        current_blocks,
                        config.overlap_tokens,
                    )
                    current_tokens = sum(estimate_tokens(item["text"]) for item in current_blocks)
                    if current_tokens + tokens > config.max_tokens:
                        current_blocks = []
                        current_tokens = 0
                else:
                    current_blocks = []
                    current_tokens = 0
            current_blocks.append(logical)
            current_tokens += tokens
    if current_blocks:
        units.append(_block_unit(current_blocks))

    semantic_by_table = {item.table_id: item for item in (table_semantics or [])}
    for table in artifact.tables:
        semantic = semantic_by_table.get(table.table_id)
        if semantic and semantic.candidate_type in {
            TableCandidateType.FIGURE_AXIS,
            TableCandidateType.LAYOUT_NOISE,
        }:
            continue
        units.extend(_table_units(table, config.max_tokens, semantic))

    chunk_payloads: list[dict[str, object]] = []
    for index, unit in enumerate(units):
        text = str(unit["text"])
        source_ids = [
            *[span.evidence_id for span in unit["spans"]],
            *unit["block_ids"],
            *unit["cell_ids"],
        ]
        digest = (
            hashlib.sha256(
                (
                    f"{artifact.source_document.sha256}|{index}|"
                    f"{'|'.join(str(value) for value in source_ids)}|{text}"
                ).encode()
            )
            .hexdigest()[:20]
            .upper()
        )
        chunk_payloads.append(
            {
                "chunk_id": f"CHK-{digest}",
                "document_id": artifact.source_document.document_id,
                "source_hash": artifact.source_document.sha256,
                "text": text,
                "token_estimate": max(1, estimate_tokens(text)),
                "section_roles": unit["roles"],
                "source_page_ids": unit["page_ids"],
                "source_block_ids": unit["block_ids"],
                "source_table_ids": unit["table_ids"],
                "source_cell_ids": unit["cell_ids"],
                "source_spans": unit["spans"],
                "table_cells": unit["table_cells"],
                "evidence_ids": [
                    (
                        str(source_id)
                        if str(source_id).startswith("EVD-")
                        else evidence_id_for_source(str(source_id))
                    )
                    for source_id in source_ids
                ],
                "relation_statement_preserved": unit["relation"],
            }
        )
    for index, payload in enumerate(chunk_payloads):
        payload["previous_chunk_id"] = chunk_payloads[index - 1]["chunk_id"] if index else None
        payload["next_chunk_id"] = (
            chunk_payloads[index + 1]["chunk_id"] if index + 1 < len(chunk_payloads) else None
        )
    return [StructureAwareChunk.model_validate(payload) for payload in chunk_payloads]


def estimate_tokens(text: str) -> int:
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    non_cjk = len(text) - cjk
    return max(1, cjk + (non_cjk + 3) // 4)


def _block_unit(
    blocks: list[LogicalBlockSpan],
) -> ChunkUnit:
    block_ids = list(dict.fromkeys(block["block"].block_id for block in blocks))
    text = "\n\n".join(block["text"] for block in blocks)
    page_ids = [
        f"page-index:{page_index}"
        for page_index in dict.fromkeys(block["block"].page_index for block in blocks)
        if page_index is not None
    ]
    roles = list(dict.fromkeys(role for block in blocks for role in block["roles"]))
    spans = [
        ChunkSourceSpan(
            source_block_id=block["block"].block_id,
            source_page_id=(
                f"page-index:{block['block'].page_index}"
                if block["block"].page_index is not None
                else None
            ),
            pdf_page_index=block["block"].page_index,
            character_start=block["character_start"],
            character_end=block["character_end"],
            evidence_id=evidence_id_for_source(
                f"{block['block'].block_id}:{block['character_start']}:{block['character_end']}"
            ),
        )
        for block in blocks
    ]
    return {
        "text": text,
        "roles": roles,
        "page_ids": page_ids,
        "block_ids": block_ids,
        "table_ids": [],
        "cell_ids": [],
        "table_cells": [],
        "spans": spans,
        "relation": _has_relation_statement(text),
    }


def _table_text(table: SourceTable) -> str:
    return _cells_text(table.cells)


def _table_units(
    table: SourceTable,
    max_tokens: int,
    semantic: TableSemanticClassification | None,
) -> list[ChunkUnit]:
    if estimate_tokens(_table_text(table)) <= max_tokens:
        groups = [table.cells]
    else:
        by_row: dict[int, list[SourceTableCell]] = defaultdict(list)
        for cell in table.cells:
            by_row[cell.row_index].append(cell)
        semantic_header_ids = (
            set(semantic.header_cell_ids) if semantic is not None else set()
        )
        header_cells = (
            [
                cell
                for cell in table.cells
                if cell.cell_id in semantic_header_ids
            ]
            if semantic_header_ids
            else [
                cell
                for row_index, row_cells in by_row.items()
                if row_index < max(1, table.header_row_count)
                for cell in row_cells
            ]
        )
        header_rows = {cell.row_index for cell in header_cells}
        groups = []
        current = list(header_cells)
        current_tokens = estimate_tokens(_cells_text(current))
        for row_index, row_cells in sorted(by_row.items()):
            if row_index in header_rows:
                continue
            row_tokens = estimate_tokens(_cells_text(row_cells))
            if len(current) > len(header_cells) and current_tokens + row_tokens > max_tokens:
                groups.append(current)
                current = list(header_cells)
                current_tokens = estimate_tokens(_cells_text(current))
            current.extend(row_cells)
            current_tokens += row_tokens
        if current:
            groups.append(current)
    units: list[ChunkUnit] = []
    roles = _table_roles(semantic)
    for cells in groups:
        unique_cells = list({cell.cell_id: cell for cell in cells}.values())
        table_text = _cells_text(unique_cells)
        text = "\n\n".join(value for value in (table.caption or "", table_text) if value.strip())
        units.append(
            {
                "text": text,
                "roles": roles,
                "page_ids": (
                    [table.source_page_id]
                    if table.source_page_id
                    else (
                        [f"page-index:{table.page_index}"] if table.page_index is not None else []
                    )
                ),
                "block_ids": [table.block_id] if table.block_id else [],
                "table_ids": [table.table_id],
                "cell_ids": [cell.cell_id for cell in unique_cells],
                "table_cells": [
                    TableCellProvenance(
                        source_table_id=table.table_id,
                        source_cell_id=cell.cell_id,
                        row_index=cell.row_index,
                        column_index=cell.column_index,
                        header_path=_header_path(
                            table.cells,
                            cell.row_index,
                            cell.column_index,
                            table.header_row_count,
                        ),
                        raw_text=cell.raw_text,
                        bbox=cell.bbox,
                        row_span=cell.row_span,
                        column_span=cell.column_span,
                        evidence_id=evidence_id_for_source(cell.cell_id),
                        locator=CanonicalEvidenceLocator(
                            locator_type=EvidenceLocatorType.TABLE_CELL,
                            source_page_id=table.source_page_id,
                            pdf_page_index=table.pdf_page_index,
                            source_block_id=table.block_id,
                            source_table_id=table.table_id,
                            source_cell_ids=[cell.cell_id],
                            table_row_index=cell.row_index,
                            table_column_index=cell.column_index,
                            table_header_path=_header_path(
                                table.cells,
                                cell.row_index,
                                cell.column_index,
                                table.header_row_count,
                            ),
                            bbox=cell.bbox,
                            source_checksum=cell.source_checksum,
                            parse_method=table.extraction_method,
                        ),
                    )
                    for cell in unique_cells
                ],
                "spans": [],
                "relation": _has_relation_statement(text),
            }
        )
    return units


def _cells_text(cells: Sequence[SourceTableCell]) -> str:
    rows: dict[int, dict[int, str]] = defaultdict(dict)
    for cell in cells:
        rows[cell.row_index][cell.column_index] = cell.raw_text
    return "\n".join(
        "\t".join(columns.get(index, "") for index in range(max(columns) + 1))
        for _, columns in sorted(rows.items())
        if columns
    )


def _header_path(
    cells: Sequence[SourceTableCell],
    row_index: int,
    column_index: int,
    header_row_count: int,
) -> list[str]:
    headers = [
        str(cell.raw_text).strip()
        for cell in cells
        if cell.column_index <= column_index < cell.column_index + cell.column_span
        and int(cell.row_index) < min(row_index, max(1, header_row_count))
        and str(cell.raw_text).strip()
    ]
    row_label = next(
        (
            str(cell.raw_text).strip()
            for cell in cells
            if int(cell.row_index) == row_index
            and int(cell.column_index) == 0
            and str(cell.raw_text).strip()
        ),
        "",
    )
    return list(dict.fromkeys([*headers, *([row_label] if row_label else [])]))


_MIXED_HEADING = re.compile(
    r"(?im)^(?:\s*(?:\d+(?:\.\d+)*\.?\s*)?"
    r"(conclusions?|references|结论|参考文献)\s*)$"
)


def _logical_block_spans(
    block: SourceBlock,
    roles: list[SectionRole],
) -> list[LogicalBlockSpan]:
    text = block.raw_text
    matches = list(_MIXED_HEADING.finditer(text))
    boundaries = sorted({0, len(text), *[match.start() for match in matches]})
    spans: list[LogicalBlockSpan] = []
    for start, end in zip(boundaries, boundaries[1:], strict=False):
        segment = text[start:end]
        if not segment.strip():
            continue
        folded = segment.lstrip().casefold()
        segment_roles = roles
        if re.match(r"(?:\d+(?:\.\d+)*\.?\s*)?(references|参考文献)\b", folded):
            segment_roles = [SectionRole.REFERENCE]
        elif re.match(
            r"(?:\d+(?:\.\d+)*\.?\s*)?(conclusions?|结论)\b",
            folded,
        ):
            segment_roles = [SectionRole.CONCLUSION_SECONDARY_SUMMARY]
        spans.append(
            {
                "block": block,
                "text": segment.strip(),
                "character_start": start,
                "character_end": end,
                "roles": segment_roles,
            }
        )
    return spans or [
        {
            "block": block,
            "text": text,
            "character_start": 0,
            "character_end": len(text),
            "roles": roles,
        }
    ]


def _requires_role_boundary(
    previous: list[SectionRole],
    current: list[SectionRole],
) -> bool:
    protected = {
        SectionRole.ABSTRACT,
        SectionRole.CONCLUSION_SECONDARY_SUMMARY,
        SectionRole.REFERENCE,
    }
    return set(previous) != set(current) and bool(
        set(previous) & protected or set(current) & protected
    )


def _table_roles(
    semantic: TableSemanticClassification | None,
) -> list[SectionRole]:
    if semantic is None or semantic.candidate_type == TableCandidateType.UNCERTAIN:
        return [SectionRole.AMBIGUOUS]
    mapping = {
        TablePurpose.FORMULATION: SectionRole.FORMULATION,
        TablePurpose.SAMPLE_DEFINITION: SectionRole.SAMPLE_DEFINITION,
        TablePurpose.PROCEDURE: SectionRole.SYNTHESIS_PROCEDURE,
        TablePurpose.TEST_CONDITION: SectionRole.TEST_METHOD,
        TablePurpose.MEASUREMENT: SectionRole.MEASUREMENT_RESULTS,
        TablePurpose.UNRELATED: SectionRole.IRRELEVANT,
        TablePurpose.UNRESOLVED: SectionRole.AMBIGUOUS,
    }
    return list(dict.fromkeys(mapping[purpose] for purpose in semantic.purposes)) or [
        SectionRole.AMBIGUOUS
    ]


def _has_relation_statement(text: str) -> bool:
    folded = text.casefold()
    return any(statement in folded for statement in RELATION_STATEMENTS)


def _overlap_blocks(
    blocks: list[LogicalBlockSpan],
    overlap_tokens: int,
) -> list[LogicalBlockSpan]:
    selected: list[LogicalBlockSpan] = []
    tokens = 0
    for block in reversed(blocks):
        estimate = estimate_tokens(block["text"])
        if selected and tokens + estimate > overlap_tokens:
            break
        if estimate > overlap_tokens:
            break
        selected.append(block)
        tokens += estimate
    return list(reversed(selected))
