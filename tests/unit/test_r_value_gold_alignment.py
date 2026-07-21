from backend.domain.unified_extraction_schemas import DocumentPackage


def test_r_value_gold_alignment(v3_packages: dict[str, DocumentPackage]) -> None:
    gold = v3_packages["LIT-BF8CB545F1A3"].gold_validation
    checks = [
        item
        for item in gold
        if item.assertion_id.startswith("GOLD-LIT-BF8CB545F1A3-sample-variable:WPU")
        and item.field_name == "R_value"
    ]
    assert len(checks) == 5
    assert all(item.passed for item in checks)
