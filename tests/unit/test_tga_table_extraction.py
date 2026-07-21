from backend.domain.unified_extraction_schemas import DocumentPackage


def test_tga_table_extraction(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    table_numbers = {table.table_number for table in package.tables}
    assert {"3.11", "5.5", "6.3"} <= table_numbers
    tga = [
        item
        for item in package.measurements
        if item.property_name in {"T5_pct_c", "T10_pct_c", "T50_pct_c", "Tmax_c"}
    ]
    assert len(tga) == 16
    assert all(item.test_method_id and item.source_cell_id for item in tga)
