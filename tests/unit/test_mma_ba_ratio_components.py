from backend.domain.unified_extraction_schemas import DocumentPackage


def test_mma_ba_ratio_components(
    v3_packages: dict[str, DocumentPackage],
) -> None:
    package = v3_packages["LIT-BF8CB545F1A3"]
    materials = {item.material_id: item.canonical_name for item in package.materials}
    sample = next(item for item in package.samples if item.source_sample_label == "WPU26")
    records = [
        item
        for item in package.formulation_components
        if item.sample_id == sample.sample_id and materials[item.material_id] in {"MMA", "BA"}
    ]
    actual = {(materials[item.material_id], item.basis): item.raw_value for item in records}
    assert actual == {
        ("MMA", "reported_ratio"): 2.5,
        ("BA", "reported_ratio"): 7.5,
        ("MMA", "normalized_ratio_percent"): 25.0,
        ("BA", "normalized_ratio_percent"): 75.0,
    }
