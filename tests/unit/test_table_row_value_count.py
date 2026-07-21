from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table_row_value_count(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    completeness = v3_result[2]
    assert completeness
    assert all(row["row_status"] == "passed" for row in completeness)
    assert all(row["expected_value_count"] == row["extracted_value_count"] for row in completeness)
