from backend.domain.unified_extraction_schemas import DocumentPackage


def test_english_gold_pipeline_v3(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BCAE462C8926"]
    assert {sample.source_sample_label for sample in package.samples} == {
        "PSA1",
        "PSA2",
        "PSA3",
        "PSA4",
    }
    assert len(package.gold_validation) == 86
    assert all(item.passed for item in package.gold_validation)
    assert sum(item.evidence.table_id.endswith("TABLE-3") for item in package.measurements) == 24
