from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table_row_complete_for_all_samples(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    assert all(row["expected_value_count"] == row["extracted_value_count"] for row in v3_result[2])
