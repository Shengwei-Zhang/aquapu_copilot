def test_standard_spacing_normalization(v311_packages: dict) -> None:
    methods = v311_packages["LIT-BF8CB545F1A3"].test_methods
    by_raw = {item.standard_raw: item for item in methods if item.standard_raw}
    assert by_raw["GB-T 2793-1995"].standard_canonical == "GB/T 2793-1995"
    assert by_raw["HG /T 2727-2010"].standard_canonical == "HG/T 2727-2010"
    typo = by_raw["GB/T 1049.3-2006"]
    assert typo.standard_canonical is None
    assert typo.canonicalization_status == "suspected_source_typo"
    assert typo.human_review_required
