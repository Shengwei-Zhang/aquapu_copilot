"""Contracts for routing native sample tables on physical cell evidence."""

import pytest

from backend.domain.literature_v2 import (
    SectionMapEntry,
    SectionRole,
    SourceTable,
    SourceTableCell,
    TablePurpose,
)
from backend.services.literature.explicit_table_semantics import (
    classify_explicit_sample_table,
    explicit_measurement_header,
    secondary_block_ids,
)


def _table(rows: list[list[str]], caption: str = "Table 1. Emulsion properties") -> SourceTable:
    return SourceTable(
        table_id="T1",
        document_id="article",
        source_checksum="hash",
        extraction_method="pymupdf_ruled_text_geometry",
        caption=caption,
        row_count=len(rows),
        header_row_count=1,
        column_count=len(rows[0]),
        cells=[
            SourceTableCell(
                cell_id=f"r{r}c{c}",
                table_id="T1",
                document_id="article",
                row_index=r,
                column_index=c,
                raw_text=text,
                cleaned_text=text,
                bbox=[c * 20, r * 12, c * 20 + 17, r * 12 + 10],
                source_checksum="hash",
            )
            for r, row in enumerate(rows)
            for c, text in enumerate(row)
        ],
    )


def test_explicit_grid_links_sample_cells_to_unambiguous_unit_headers() -> None:
    table = _table(
        [["样品", "平均粒径/nm", "黏度/( mPa·s)"], ["A", "20", "3. 12"], ["B", "88", "7"]]
    )
    result = classify_explicit_sample_table(table)
    assert result is not None
    assert result.purposes == [TablePurpose.SAMPLE_DEFINITION, TablePurpose.MEASUREMENT]
    assert result.sample_column_cell_ids == ["r1c0", "r2c0"]
    assert [(h.source_cell_id, h.normalized_label) for h in result.header_mappings[1:]] == [
        ("r0c1", "dispersion.particle_size"),
        ("r0c2", "dispersion.viscosity"),
    ]


@pytest.mark.parametrize(
    ("caption", "column", "second_sample"),
    [
        ("Table 1. Literature summary", "固含量/%", "B"),
        ("表1 乳液性能［3］", "固含量/%", "B"),
        ("表1 乳液性能", "固含量/%", "A"),
        ("表1 乳液性能", "平均粒径/nm 黏度/(mPa·s)", "B"),
        ("表1 乳液性能", "reference", "B"),
    ],
)
def test_uncertain_or_secondary_grid_keeps_existing_review_route(
    caption: str, column: str, second_sample: str
) -> None:
    table = _table([["样品", column], ["A", "3.0"], [second_sample, "5.1"]], caption)
    assert classify_explicit_sample_table(table) is None


def test_incompatible_unit_and_secondary_section_excluded() -> None:
    assert explicit_measurement_header("Viscosity/(MPa·s)") is None
    assert explicit_measurement_header("固含量") is None
    sections = [
        SectionMapEntry(
            section_id="S",
            role=SectionRole.THESIS_LITERATURE_REVIEW,
            source_block_ids=["B"],
            evidence_ids=["E"],
            confidence=1,
            reason="Review section",
        )
    ]
    assert secondary_block_ids(sections) == {"B"}
