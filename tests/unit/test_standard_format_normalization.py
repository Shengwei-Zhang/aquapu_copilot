from backend.domain.unified_extraction_schemas import DocumentPackage


def test_standard_format_normalization(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    methods = v31_packages["LIT-BF8CB545F1A3"].test_methods
    by_raw = {item.standard_raw: item for item in methods if item.standard_raw}
    assert by_raw["GB-T 2793-1995"].standard_normalized == "GB/T2793-1995"
    assert by_raw["HG /T 2727-2010"].standard_normalized == "HG/T2727-2010"
    assert by_raw["GB-T 2793-1995"].canonicalization_status == "formatting_normalized"
