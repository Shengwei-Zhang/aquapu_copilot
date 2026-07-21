from backend.domain.unified_extraction_schemas import DocumentPackage


def test_bdo_elongation_gold(v3_packages: dict[str, DocumentPackage]) -> None:
    checks = [
        item
        for item in v3_packages["LIT-BF8CB545F1A3"].gold_validation
        if item.field_name == "elongation_at_break"
        and any(f"WPU{index}" in item.assertion_id for index in range(11, 16))
    ]
    assert len(checks) == 5
    assert all(item.passed for item in checks)
