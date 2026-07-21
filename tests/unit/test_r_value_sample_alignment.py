from backend.domain.unified_extraction_schemas import DocumentPackage


def test_r_value_sample_alignment(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    expected = dict(
        zip(
            (f"WPU{i}" for i in range(1, 6)),
            (1.1, 1.3, 1.5, 1.7, 1.9),
            strict=True,
        )
    )
    actual = {
        sample.source_sample_label: float(sample.normalized_variable_value)
        for sample in package.samples
        if sample.source_sample_label in expected
    }
    assert actual == expected
    for label in expected:
        sample = next(item for item in package.samples if item.source_sample_label == label)
        assert {"3.5", "3.6"} == {
            table_id.rsplit("TABLE-", 1)[-1] for table_id in sample.source_table_ids
        }
