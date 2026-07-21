from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table_cell_provenance(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    for package in v3_packages.values():
        cell_ids = {cell.cell_id for cell in package.table_cells}
        assert cell_ids
        assert all(
            measurement.source_cell_id in cell_ids
            for measurement in package.measurements
            if measurement.evidence.table_id
        )
        assert all(item.source_cell_id in cell_ids for item in package.categorical_measurements)
