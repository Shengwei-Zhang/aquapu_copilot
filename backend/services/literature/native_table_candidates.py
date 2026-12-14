"""Propose sample-bound facts from the physical cells of explicit sample grids."""

from __future__ import annotations

import re
from collections.abc import Iterator
from typing import Any

from backend.domain.literature_stage3a import (
    LocalFormulationFact,
    LocalMeasurement,
    LocalSampleMention,
    SampleCreationBasis,
)
from backend.domain.unified_extraction_schemas import ValueBasis
from backend.services.literature.explicit_table_semantics import (
    EXPLICIT_SAMPLE_GRID_REASON,
    explicit_measurement_header,
)
from backend.services.literature.stage3a_field_catalog import printed_material_field

NATIVE_TABLE_CANDIDATE_VERSION = "native-sample-grid-candidates-v1"
_NUMBER = re.compile(r"[+-]?\d+(?:\.\s*\d+)?")
_RATIO = re.compile(r"\d+(?:\.\s*\d+)?\s*[:∶：]\s*\d+(?:\.\s*\d+)?")
TableCandidate = LocalSampleMention | LocalMeasurement | LocalFormulationFact


def native_table_candidates(table: dict[str, Any]) -> Iterator[TableCandidate]:
    """Each proposed value cites the printed value, its sample and all its column headers."""
    if (
        table.get("reason") != EXPLICIT_SAMPLE_GRID_REASON
        or table.get("candidate_type") != "data_table"
        or table.get("review_required")
    ):
        return
    cells = table["physical_cells"]
    by_id = {cell["cell_id"]: cell for cell in cells}
    by_position = {(cell["row_index"], cell["column_index"]): cell for cell in cells}
    for sample_cell_id in table["sample_column_cell_ids"]:
        sample = by_id[sample_cell_id]
        code = sample["raw_text"].strip()
        yield LocalSampleMention(
            local_ref=code,
            sample_code_raw=code,
            creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
            evidence_ids=[sample["evidence_id"]],
            source_quote=sample["raw_text"],
            reason="Explicit sample identifier in the table row.",
        )
        for mapping in table["header_mappings"]:
            role = mapping["semantic_role"]
            if role not in {"measurement", "formulation"}:
                continue
            header = by_id[mapping["source_cell_id"]]
            value_cell = by_position[(sample["row_index"], header["column_index"])]
            raw = value_cell["raw_text"].strip()
            header_cells = [by_id[key] for key in mapping.get("parent_header_cell_ids", [])]
            header_cells.append(header)
            header_texts = [cell["raw_text"] for cell in header_cells]
            header_evidence = [cell["evidence_id"] for cell in header_cells]
            # A PDF may insert whitespace after a printed decimal point. Preserve digits
            # and precision, while leaving ranges, footnotes and compound values for review.
            numeric = _NUMBER.fullmatch(raw)
            value = re.sub(r"(?<=\.)\s+(?=\d)", "", raw)
            common = dict(
                local_ref=value_cell["cell_id"],
                local_sample_ref=code,
                raw_value=value,
                table_id=table["table_id"],
                cell_evidence_ids=[value_cell["evidence_id"]],
                row_header_evidence_ids=[sample["evidence_id"]],
                column_header_evidence_ids=header_evidence,
                evidence_ids=[value_cell["evidence_id"], sample["evidence_id"], *header_evidence],
                header_path=[code, *header_texts],
                reason="Sample and reported value occupy the same physical table row.",
            )
            if role == "measurement":
                property_header = explicit_measurement_header(header["raw_text"])
                if not numeric or property_header is None:
                    continue
                property_code, unit = property_header
                yield LocalMeasurement(
                    **common,
                    # A property label supplies no experimental protocol. The existing
                    # dependency gate keeps this candidate pending a supported method.
                    local_test_method_ref=f"unresolved-method:{header['cell_id']}",
                    canonical_property_code=property_code,
                    property_name_raw=header["raw_text"],
                    raw_unit=unit,
                )
                continue
            material = header["raw_text"].strip()
            header_path = " ".join("".join(part.split()) for part in header_texts)
            ratio = _RATIO.fullmatch(raw) and (
                "质量比" in header_path or "massratio" in header_path.lower()
            )
            unit_match = re.search(r"/(mg|mL|g)(?![A-Za-z/])", header_path)
            if not ratio and not (numeric and unit_match):
                continue
            formulation_unit = unit_match.group(1) if unit_match and not ratio else None
            field = None if ratio else printed_material_field(material)
            yield LocalFormulationFact(
                **common,
                canonical_field_code=field,
                unmapped_concept=None if field else material,
                unmapped_reason=(
                    None if field else "No exact dictionary field for this printed quantity."
                ),
                material_name_raw=material,
                raw_unit=formulation_unit,
                value_basis=ValueBasis.VOLUME if formulation_unit == "mL" else ValueBasis.MASS,
            )
