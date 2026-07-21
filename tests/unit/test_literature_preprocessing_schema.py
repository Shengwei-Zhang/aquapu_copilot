"""Review workbook keeps candidates, samples, evidence, and lineage separate."""

import json
import runpy
from pathlib import Path

from openpyxl import Workbook, load_workbook

preprocess = runpy.run_path("scripts/preprocess_literature_data.py")["preprocess"]


def test_preprocessing_writes_review_first_schema(tmp_path: Path) -> None:
    source = tmp_path / "source.xlsx"
    output = tmp_path / "output.xlsx"
    report = tmp_path / "report.json"
    workbook = Workbook()
    assert workbook.active is not None
    workbook.remove(workbook.active)
    _sheet(
        workbook,
        "Sources",
        ["source_id", "filename", "relevance_status", "duplicate_of"],
        [["LIT-ABC", "paper.pdf", "high", None]],
    )
    evidence_headers = [
        "evidence_id",
        "source_id",
        "filename",
        "page_number",
        "field",
        "source_value",
        "source_unit",
        "normalized_value",
        "normalized_unit",
        "source_text",
        "review_status",
    ]
    _sheet(workbook, "Measurements", evidence_headers, [])
    _sheet(
        workbook,
        "Process_Conditions",
        evidence_headers,
        [
            [
                "E-1",
                "LIT-ABC",
                "paper.pdf",
                1,
                "reaction_time_h",
                2,
                "h",
                2,
                "h",
                "reacted for 2 h",
                "needs_review",
            ]
        ],
    )
    _sheet(
        workbook,
        "Components",
        [
            "source_id",
            "filename",
            "page_number",
            "component_name",
            "role",
            "review_status",
        ],
        [],
    )
    _sheet(
        workbook,
        "Mapped_Table_Values",
        [
            "source_id",
            "filename",
            "page_number",
            "field",
            "source_value",
            "row_context_json",
            "review_status",
        ],
        [["LIT-ABC", "paper.pdf", 2, "viscosity_mpas", "50", "[]", "needs_review"]],
    )
    workbook.save(source)

    preprocess(source, output, report)

    result = load_workbook(output, read_only=True, data_only=True)
    assert "Candidate_Experiments" in result.sheetnames
    assert "Material_Mentions" in result.sheetnames
    assert "Samples" in result.sheetnames
    assert "Test_Methods" in result.sheetnames
    assert "Measurements" in result.sheetnames
    assert "Record_Lineage" in result.sheetnames
    assert "Experiments" not in result.sheetnames
    assert "Components" not in result.sheetnames
    process = _records(result, "Process_Conditions")
    assert process[0]["prepolymer_time_min"] is None
    provenance = _records(result, "Provenance")
    assert all(row["candidate_id"] and row["sample_id"] for row in provenance)
    assert all(row["record_type"] and row["measurement_scope"] for row in provenance)
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["orphan_provenance_records"] == 0


def _sheet(
    workbook: Workbook,
    name: str,
    headers: list[str],
    rows: list[list[object]],
) -> None:
    sheet = workbook.create_sheet(name)
    sheet.append(headers)
    for row in rows:
        sheet.append(row)


def _records(workbook: object, name: str) -> list[dict[str, object]]:
    sheet = workbook[name]  # type: ignore[index]
    rows = sheet.iter_rows(values_only=True)
    headers = [str(value) for value in next(rows)]
    return [dict(zip(headers, row, strict=True)) for row in rows]
