from backend.domain.unified_extraction_schemas import DocumentPackage


def test_chinese_gold_pipeline_v3(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    assert len(package.gold_validation) == 75
    assert all(item.passed for item in package.gold_validation)
    assert len(package.measurements) == 221
    assert len(package.table_cells) == 386
