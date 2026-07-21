from backend.domain.unified_extraction_schemas import DocumentPackage


def test_suspected_standard_typo_review(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    package = v31_packages["LIT-BF8CB545F1A3"]
    method = next(
        item for item in package.test_methods if item.standard_raw == "GB/T 1049.3-2006"
    )
    assert method.standard_canonical is None
    assert method.canonicalization_status == "suspected_source_typo"
    assert method.human_review_required
    assert any(
        item.issue_type == "suspected_standard_typo"
        and item.entity_id == method.test_method_id
        for item in package.review_decisions
    )
