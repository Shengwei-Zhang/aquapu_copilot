from backend.domain.unified_extraction_schemas import DocumentPackage


def test_no_absence_from_not_mentioned(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    records = v31_packages["LIT-BF8CB545F1A3"].categorical_measurements
    gel = [item for item in records if item.property_name == "gel_presence"]
    assert gel
    assert not any(
        item.normalized_category == "absent"
        and "无凝胶" not in item.raw_text_value
        for item in gel
    )
    assert all(
        not item.modeling_eligible
        for item in gel
        if item.assertion_type == "not_mentioned"
    )
