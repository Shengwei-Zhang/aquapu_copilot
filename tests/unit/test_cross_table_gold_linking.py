from backend.domain.unified_extraction_schemas import DocumentPackage


def test_cross_table_gold_linking(v3_packages: dict[str, DocumentPackage]) -> None:
    checks = [
        item
        for item in v3_packages["LIT-BF8CB545F1A3"].gold_validation
        if item.assertion_type == "cross_table_link"
    ]
    assert len(checks) == 3
    assert all(item.passed for item in checks)
