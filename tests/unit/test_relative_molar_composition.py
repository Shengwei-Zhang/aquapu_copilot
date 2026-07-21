from backend.domain.unified_extraction_schemas import DocumentPackage


def test_table1_values_are_relative_molar_composition(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    components = v2_packages["LIT-BCAE462C8926"].formulation_components
    assert components
    assert all(item.basis == "relative_molar_composition" for item in components)
    assert all(item.raw_unit == "molar_ratio" for item in components)
