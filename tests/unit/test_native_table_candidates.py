"""Printed units, row identity and exact material roles for native table candidates."""

from typing import Any

import pytest

from backend.domain.literature_stage3a import LocalFormulationFact, LocalMeasurement
from backend.services.literature.explicit_table_semantics import EXPLICIT_SAMPLE_GRID_REASON
from backend.services.literature.native_table_candidates import native_table_candidates


def _table(header: str, value: str, role: str, parent: str = "") -> dict[str, Any]:
    def cell(key: str, row: int, col: int, text: str) -> dict[str, Any]:
        return dict(cell_id=key, row_index=row, column_index=col, raw_text=text, evidence_id=key)

    return {
        "reason": EXPLICIT_SAMPLE_GRID_REASON,
        "candidate_type": "data_table",
        "table_id": "T",
        "physical_cells": [
            cell("P", 0, 1, parent),
            cell("H", 1, 1, header),
            cell("S", 2, 0, "WPU4"),
            cell("V", 2, 1, value),
        ],
        "sample_column_cell_ids": ["S"],
        "header_mappings": [
            dict(
                semantic_role=role,
                source_cell_id="H",
                parent_header_cell_ids=["P"] if parent else [],
            )
        ],
    }


@pytest.mark.parametrize(
    ("header", "parent", "value", "field", "unit"),
    [
        ("DDI", "质量/g", "12. 09", "formulation.diisocyanate_polyisocyanate", "g"),
        ("PTMEG", "质量/mg", "12. 09", "formulation.polyol", "mg"),
        ("TEA 体 积/mL", "", "2. 15", "formulation.neutralizer", "mL"),
        ("DDI ∶IPDI 质量比", "", "1 ∶1", None, None),
        ("X", "质量/g", "3. 00", None, "g"),
    ],
)
def test_grouped_formulation_headers(
    header: str, parent: str, value: str, field: str | None, unit: str | None
) -> None:
    sample, fact = native_table_candidates(_table(header, value, "formulation", parent))
    assert isinstance(fact, LocalFormulationFact)
    assert sample.local_ref == fact.local_sample_ref == "WPU4"
    assert (fact.canonical_field_code, fact.raw_unit) == (field, unit)
    assert fact.raw_value == value.replace(". ", ".")
    assert fact.cell_evidence_ids == ["V"]
    assert fact.row_header_evidence_ids == ["S"]
    assert fact.column_header_evidence_ids == (["P", "H"] if parent else ["H"])


def test_property_row_requires_printed_unit_and_preserves_evidence() -> None:
    _, value = native_table_candidates(_table("平均粒径/nm", "81. 43", "measurement"))
    assert isinstance(value, LocalMeasurement)
    assert (value.raw_value, value.raw_unit) == ("81.43", "nm")
    assert value.evidence_ids == ["V", "S", "H"]
    assert value.local_test_method_ref.startswith("unresolved-method:")
    assert len(list(native_table_candidates(_table("黏度/MPa·s", "81", "measurement")))) == 1
    assert len(list(native_table_candidates(_table("平均粒径/nm", "< 81", "measurement")))) == 1
