from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table_caption_number_not_data(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    r_cells = [
        cell.cell_value_raw for cell in package.table_cells if cell.property_name == "R_value"
    ]
    assert "3.5" not in r_cells
    assert "3.6" not in r_cells
    assert not any(issue.code == "caption_number_as_data" for issue in package.validation_issues)
