from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table_cell_gold_values(v3_packages: dict[str, DocumentPackage]) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    cells = {
        (cell.column_label_raw, cell.property_name): cell.cell_value_normalized
        for cell in package.table_cells
    }
    assert cells[("WPU1", "R_value")] == 1.1
    assert cells[("WPU15", "elongation_at_break")] == 399.1
