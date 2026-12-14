"""Resolve explicit sample axes and unit-bearing headers on native PDF grids."""

from __future__ import annotations

import re
import unicodedata

from backend.domain.literature_v2 import (
    SectionMapEntry,
    SectionRole,
    SourceTable,
    SourceTableCell,
    TableCandidateType,
    TableHeaderSemanticMapping,
    TablePurpose,
    TableSemanticClassification,
)
from backend.services.literature.stage2_chunking import evidence_id_for_source

EXPLICIT_SAMPLE_GRID_REASON = "native_sample_grid_with_explicit_headers_v1"
_SECONDARY_ROLES = {
    SectionRole.ABSTRACT,
    SectionRole.INTRODUCTION_BACKGROUND,
    SectionRole.THESIS_LITERATURE_REVIEW,
    SectionRole.CONCLUSION_SECONDARY_SUMMARY,
    SectionRole.REFERENCE,
    SectionRole.IRRELEVANT,
    SectionRole.PATENT_CLAIMS,
}
_SECONDARY_CAPTION = re.compile(
    r"文献|前人|引自|转引|摘自|据报道|综述|"
    r"\b(literature|references?|reported|reproduced|adapted|published|review)\b|"
    r"[\[［【]\s*\d+[\d,，–—\s-]*[\]］】]",
    re.IGNORECASE,
)


def secondary_block_ids(sections: list[SectionMapEntry]) -> set[str]:
    """Retain the document's source-scope exclusions when routing physical tables."""
    return {
        block_id
        for section in sections
        if section.role in _SECONDARY_ROLES
        for block_id in section.source_block_ids
    }


_MEASUREMENT_HEADERS = (
    (r"(?:固含量|固体含量|solids?content)", "%", "dispersion.solids_content"),
    (r"(?:平均粒径|粒径|(?:mean|average)?particlesize)", "nm", "dispersion.particle_size"),
    (r"(?:黏度|粘度|viscosity)", "mPa·s", "dispersion.viscosity"),
)


def _compact(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def explicit_measurement_header(text: str) -> tuple[str, str] | None:
    """Accept a single property and its explicit unit, including case-sensitive SI prefixes."""
    header = _compact(text)
    for names, unit, code in _MEASUREMENT_HEADERS:
        token = re.escape(unit)
        if re.fullmatch(rf"(?i:{names})(?:/{token}|/?\({token}\))", header):
            return code, unit
    return None


def _column_mapping(
    path: list[SourceTableCell], column: int, recipe: bool
) -> TableHeaderSemanticMapping | None:
    leaf = path[-1]
    text = _compact(leaf.raw_text)
    label = leaf.raw_text
    if column == 0 and text.casefold() in {"样品", "样品编号", "sample", "sampleid", "samplecode"}:
        role = "sample_id"
    elif recipe and column > 0:
        # A material under a mass header inherits the parent's printed unit.
        full_header = " ".join(_compact(cell.raw_text) for cell in path)
        if not re.search(r"质量比|massratio|/(?:g|mg|mL)\b", full_header, re.IGNORECASE):
            return None
        role = "formulation"
    elif column > 0 and (measurement := explicit_measurement_header(text)):
        label, _ = measurement
        role = "measurement"
    elif column > 0 and text.casefold() in {"外观", "乳液外观", "appearance"}:
        role = "observation"
    else:
        return None
    return TableHeaderSemanticMapping(
        source_cell_id=leaf.cell_id,
        normalized_label=label,
        semantic_role=role,
        parent_header_cell_ids=[cell.cell_id for cell in path[:-1]],
    )


def classify_explicit_sample_table(table: SourceTable) -> TableSemanticClassification | None:
    """Bind a rectangular physical sample grid before scheduling provider requests."""
    if (
        table.extraction_method != "pymupdf_ruled_text_geometry"
        or not table.caption
        or _SECONDARY_CAPTION.search(table.caption)
        or table.review_issues
        or table.is_cross_page_continuation
        or table.header_row_count < 1
        or table.row_count - table.header_row_count < 2
        or table.column_count < 2
    ):
        return None
    if any(
        not cell.bbox
        or not cell.raw_text.strip()
        or cell.column_index + cell.column_span > table.column_count
        or cell.row_index + cell.row_span > table.row_count
        for cell in table.cells
    ):
        return None
    headers = [cell for cell in table.cells if cell.row_index < table.header_row_count]
    body = [cell for cell in table.cells if cell.row_index >= table.header_row_count]
    indexed = {(cell.row_index, cell.column_index): cell for cell in body}
    if len(indexed) != len(body) or any(
        cell.row_span != 1 or cell.column_span != 1 for cell in body
    ):
        return None
    recipe = bool(re.search(r"配方|\b(?:formulations?|formula)\b", table.caption, re.IGNORECASE))
    mappings: list[TableHeaderSemanticMapping] = []
    samples: list[SourceTableCell] = []
    for column in range(table.column_count):
        path = sorted(
            (
                cell
                for cell in headers
                if cell.column_index <= column < cell.column_index + cell.column_span
            ),
            key=lambda cell: cell.row_index,
        )
        # Reject gaps, overlaps and a grouped header without its own resolved leaf.
        levels = [i for cell in path for i in range(cell.row_index, cell.row_index + cell.row_span)]
        if levels != list(range(table.header_row_count)) or path[-1].column_span != 1:
            return None
        mapping = _column_mapping(path, column, recipe)
        if mapping is None:
            return None
        mappings.append(mapping)
        for row in range(table.header_row_count, table.row_count):
            cell = indexed.get((row, column))
            if cell is None:
                return None
            if column == 0:
                if not re.fullmatch(r"[\w][\w./-]{0,39}", cell.raw_text.strip()):
                    return None
                samples.append(cell)
            elif (
                mapping.semantic_role == "measurement"
                and not re.fullmatch(r"[+-]?\d+(?:\.\s*\d+)?", cell.raw_text.strip())
                or recipe
                and not re.fullmatch(
                    r"\d+(?:\.\s*\d+)?(?:\s*[∶:：]\s*\d+(?:\.\s*\d+)?)?", cell.raw_text.strip()
                )
            ):
                return None
    if len({_compact(cell.raw_text).casefold() for cell in samples}) != len(samples):
        return None
    if not recipe and not any(mapping.semantic_role == "measurement" for mapping in mappings):
        return None
    return TableSemanticClassification(
        table_id=table.table_id,
        candidate_type=TableCandidateType.DATA_TABLE,
        purposes=[
            TablePurpose.SAMPLE_DEFINITION,
            TablePurpose.FORMULATION if recipe else TablePurpose.MEASUREMENT,
        ],
        header_cell_ids=[cell.cell_id for cell in headers],
        sample_column_cell_ids=[cell.cell_id for cell in samples],
        header_mappings=mappings,
        confidence=1.0,
        reason=EXPLICIT_SAMPLE_GRID_REASON,
        evidence_ids=[
            *([table.caption_evidence_id] if table.caption_evidence_id else []),
            *[evidence_id_for_source(cell.cell_id) for cell in table.cells],
        ],
    )
