"""Shared OpenPyXL formatting and workbook-validation primitives."""

from collections.abc import Iterable
from typing import Any

from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

from backend.domain.unified_extraction_schemas import (
    HumanReviewState,
    ReviewPriority,
)

HEADER_FILL = "1F4E78"
REVIEW_STATUS_VALUES = tuple(item.value for item in HumanReviewState)
PRIORITY_VALUES = tuple(item.value for item in ReviewPriority)


class WorkbookExporter:
    """Apply consistent interaction and display rules to project workbooks."""

    def apply_header_style(self, sheet: Any) -> None:
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor=HEADER_FILL)
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    def apply_review_status_dropdown(
        self,
        sheet: Any,
        column: int,
    ) -> None:
        self._add_list_validation(sheet, column, REVIEW_STATUS_VALUES)

    def apply_priority_dropdown(self, sheet: Any, column: int) -> None:
        self._add_list_validation(sheet, column, PRIORITY_VALUES)

    def apply_review_conditional_format(
        self,
        sheet: Any,
        *,
        status_column: int,
        priority_column: int,
        column_count: int,
    ) -> None:
        status_letter = get_column_letter(status_column)
        priority_letter = get_column_letter(priority_column)
        row_range = f"A2:{get_column_letter(column_count)}{max(sheet.max_row, 2)}"
        for value, color in {
            ReviewPriority.P0.value: "F4CCCC",
            ReviewPriority.P1.value: "FCE5CD",
            ReviewPriority.P2.value: "FFF2CC",
        }.items():
            sheet.conditional_formatting.add(
                row_range,
                FormulaRule(  # type: ignore[no-untyped-call]
                    formula=[f'${priority_letter}2="{value}"'],
                    fill=PatternFill("solid", fgColor=color),
                ),
            )
        for value, color in {
            HumanReviewState.APPROVED.value: "D9EAD3",
            HumanReviewState.REJECTED.value: "F4CCCC",
            HumanReviewState.MODIFIED.value: "CFE2F3",
            HumanReviewState.NEEDS_FOLLOWUP.value: "FCE5CD",
        }.items():
            sheet.conditional_formatting.add(
                f"{status_letter}2:{status_letter}{max(sheet.max_row, 2)}",
                FormulaRule(  # type: ignore[no-untyped-call]
                    formula=[f'${status_letter}2="{value}"'],
                    fill=PatternFill("solid", fgColor=color),
                ),
            )

    def set_column_widths(
        self,
        sheet: Any,
        headers: Iterable[str],
    ) -> None:
        for index, header in enumerate(headers, start=1):
            width = 18
            if header in {"document_id", "entity_id", "review_unit_id"}:
                width = 42
            elif header in {
                "title",
                "review_comment",
                "source_quote",
                "raw_json",
            }:
                width = 60
            sheet.column_dimensions[get_column_letter(index)].width = width
        for row in sheet.iter_rows(min_row=2):
            sheet.row_dimensions[row[0].row].height = 42
            for cell in row:
                cell.alignment = Alignment(wrap_text=True, vertical="top")

    def freeze_review_sheet(self, sheet: Any) -> None:
        sheet.freeze_panes = "A2"

    def add_filters(self, sheet: Any) -> None:
        sheet.auto_filter.ref = sheet.dimensions

    def write_formula_cell(
        self,
        sheet: Any,
        *,
        row: int,
        column: int,
        formula: str,
    ) -> None:
        if not formula.startswith("="):
            raise ValueError("Excel formulas must begin with '='.")
        sheet.cell(row, column).value = formula

    def style_sheet(self, sheet: Any, headers: list[str]) -> None:
        self.apply_header_style(sheet)
        self.freeze_review_sheet(sheet)
        self.add_filters(sheet)
        self.set_column_widths(sheet, headers)
        sheet.sheet_view.showGridLines = False

    def validate_workbook_structure(
        self,
        workbook: Any,
        required_sheets: Iterable[str],
    ) -> list[str]:
        missing = sorted(set(required_sheets) - set(workbook.sheetnames))
        return [f"missing_sheet:{name}" for name in missing]

    def _add_list_validation(
        self,
        sheet: Any,
        column: int,
        values: tuple[str, ...],
    ) -> None:
        validation = DataValidation(
            type="list",
            formula1=f'"{",".join(values)}"',
        )
        sheet.add_data_validation(validation)
        letter = get_column_letter(column)
        validation.add(f"{letter}2:{letter}1048576")
