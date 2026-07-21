from backend.domain.unified_extraction_schemas import DocumentPackage


def test_bdo_elongation_complete(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    expected = dict(
        zip(
            (f"WPU{i}" for i in range(11, 16)),
            (653.8, 528.2, 463.9, 421.0, 399.1),
            strict=True,
        )
    )
    samples = {sample.sample_id: sample.source_sample_label for sample in package.samples}
    actual = {
        samples[item.sample_id]: float(item.raw_value)
        for item in package.measurements
        if item.property_name == "elongation_at_break" and samples.get(item.sample_id) in expected
    }
    assert actual == expected
    assert all(
        item.source_cell_id and item.test_method_id
        for item in package.measurements
        if samples.get(item.sample_id) in expected and item.property_name == "elongation_at_break"
    )
