from __future__ import annotations

from copy import copy
from pathlib import Path

from openpyxl import load_workbook


BASE = Path("/Users/zhangsw/Downloads/LIT-F565FED81802_review (5).xlsx")
INTERMEDIATE = Path(
    "/private/tmp/codex-review-fix-01a09f7c/artifact_reviewed_intermediate.xlsx"
)
OUTPUT = Path(
    "/Users/zhangsw/code/LLM-Material/outputs/"
    "01a09f7c-1215-7543-ab29-98e799bb8036/"
    "LIT-F565FED81802_reviewed_upload_ready.xlsx"
)
ENTITY_SHEETS = (
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
    "Derived_Features",
)
REVIEWER_COLUMNS = (
    "review_decision",
    "corrected_value",
    "corrected_unit",
    "corrected_sample_id",
    "corrected_field_code",
    "replacement_evidence_ids",
    "reviewer_comment",
)


def header_map(worksheet):
    return {
        str(cell.value): index
        for index, cell in enumerate(worksheet[1], start=1)
        if cell.value is not None
    }


baseline = load_workbook(BASE, data_only=False)
reviewed = load_workbook(INTERMEDIATE, data_only=False)

for sheet_name in ENTITY_SHEETS:
    target_sheet = baseline[sheet_name]
    source_sheet = reviewed[sheet_name]
    target_headers = header_map(target_sheet)
    source_headers = header_map(source_sheet)
    source_max_row = source_sheet.max_row or 1
    source_rows = {
        str(source_sheet.cell(row=row_index, column=source_headers["review_row_id"]).value): row_index
        for row_index in range(2, source_max_row + 1)
        if source_sheet.cell(row=row_index, column=source_headers["review_row_id"]).value
    }

    for target_row in range(2, target_sheet.max_row + 1):
        review_row_id = target_sheet.cell(
            row=target_row, column=target_headers["review_row_id"]
        ).value
        if review_row_id is None:
            continue
        source_row = source_rows.get(str(review_row_id))
        if source_row is None:
            raise RuntimeError(f"Missing review row {sheet_name}:{review_row_id}")
        for column_name in REVIEWER_COLUMNS:
            value = source_sheet.cell(
                row=source_row, column=source_headers[column_name]
            ).value
            if value not in (None, ""):
                target_sheet.cell(
                    row=target_row, column=target_headers[column_name]
                ).value = value

target_missing = baseline["Missing_Facts"]
source_missing = reviewed["Missing_Facts"]
original_missing_max_row = target_missing.max_row
for row_index in range(2, max(target_missing.max_row, source_missing.max_row) + 1):
    for column_index in range(1, 16):
        target_missing.cell(row=row_index, column=column_index).value = None

target_style_row = 2
output_row = 2
for source_row in range(2, source_missing.max_row + 1):
    values = [
        source_missing.cell(row=source_row, column=column_index).value
        for column_index in range(1, 16)
    ]
    if not any(value not in (None, "") for value in values):
        continue
    for column_index, value in enumerate(values, start=1):
        target_cell = target_missing.cell(row=output_row, column=column_index)
        target_cell.value = value
        if output_row > target_missing.max_row or not target_cell.has_style:
            template_cell = target_missing.cell(
                row=target_style_row, column=column_index
            )
            target_cell._style = copy(template_cell._style)
            target_cell.alignment = copy(template_cell.alignment)
            target_cell.protection = copy(template_cell.protection)
    if output_row > original_missing_max_row:
        target_missing.row_dimensions[output_row].height = target_missing.row_dimensions[
            target_style_row
        ].height
    output_row += 1
target_missing.auto_filter.ref = f"A1:O{max(output_row - 1, 2)}"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
baseline.save(OUTPUT)
print(OUTPUT)
