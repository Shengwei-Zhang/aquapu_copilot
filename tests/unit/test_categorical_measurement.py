from backend.domain.unified_extraction_schemas import DocumentPackage


def test_categorical_measurement(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    records = package.categorical_measurements
    assert records
    neutral_120 = next(
        item
        for item in records
        if item.sample_id.endswith("NEUTRALIZATION-120")
        and item.property_name == "emulsification_status"
    )
    assert neutral_120.raw_text_value == "乳化失败"
    assert neutral_120.normalized_category == "failed"
    assert all(item.raw_text_value for item in records)
