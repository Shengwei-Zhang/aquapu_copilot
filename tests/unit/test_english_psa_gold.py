from backend.domain.unified_extraction_schemas import DocumentPackage


def test_english_psa_gold(v3_packages: dict[str, DocumentPackage]) -> None:
    gold = v3_packages["LIT-BCAE462C8926"].gold_validation
    assert len(gold) == 86
    assert all(item.passed for item in gold)
