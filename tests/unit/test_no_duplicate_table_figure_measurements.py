from backend.domain.unified_extraction_schemas import DocumentPackage


def test_figure4_does_not_duplicate_table3_measurements(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    package = v2_packages["LIT-BCAE462C8926"]
    figure4 = next(figure for figure in package.figures if figure.figure_number == "4")
    assert figure4.validation_only is True
    assert figure4.data_points == []
    assert all(
        measurement.source_priority == "table"
        for measurement in package.measurements
        if measurement.evidence.table_id
    )
