from backend.domain.unified_extraction_schemas import DocumentPackage


def test_test_standards_are_scoped_to_matching_method(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    methods = {
        method.property_name: method for method in v2_packages["LIT-BF8CB545F1A3"].test_methods
    }
    assert methods["viscosity"].standard_normalized == "GB9751-88"
    assert methods["shear_strength"].standard_normalized == "HG /T 2727-2010"
    assert methods["tensile"].standard_normalized == "GB/T 1049.3-2006"
    assert "HG/T 2409-92" not in (methods["viscosity"].standard_source_quote or "")
