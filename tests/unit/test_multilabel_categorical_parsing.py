from backend.domain.unified_extraction_schemas import DocumentPackage


def test_multilabel_categorical_parsing(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    package = v31_packages["LIT-BF8CB545F1A3"]
    sample = next(item for item in package.samples if item.source_sample_label == "WPU24")
    records = {
        item.property_name: item.normalized_category
        for item in package.categorical_measurements
        if item.sample_id == sample.sample_id
    }
    assert records["appearance_color"] == "milky"
    assert records["gel_presence"] == "slight"
