from backend.domain.unified_extraction_schemas import DocumentPackage


def test_cross_table_sample_linking_v2(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    package = v2_packages["LIT-BF8CB545F1A3"]
    wpu6 = next(sample for sample in package.samples if sample.source_sample_label == "WPU6")
    assert len(wpu6.source_table_ids) == 2
    assert {table_id.rsplit("-", 1)[-1] for table_id in wpu6.source_table_ids} == {
        "3.7",
        "3.8",
    }
