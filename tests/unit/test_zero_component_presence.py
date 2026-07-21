from backend.domain.unified_extraction_schemas import DocumentPackage


def test_zero_components_are_explicitly_absent(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    components = v2_packages["LIT-BCAE462C8926"].formulation_components
    zero_components = [item for item in components if item.normalized_value == 0]
    assert zero_components
    assert all(item.component_presence is False for item in zero_components)
