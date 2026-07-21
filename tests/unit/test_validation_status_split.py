from backend.domain.unified_extraction_schemas import DocumentPackage


def test_validation_status_split(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    package = v31_packages["LIT-BCAE462C8926"]
    records = [
        *package.tables,
        *package.figures,
        *package.measurements,
        *package.test_methods,
    ]
    assert all(item.deterministic_validation_status == "passed" for item in records)
    assert all(item.llm_audit_status == "not_run" for item in records)
    assert all(item.review_basis == "deterministic_only" for item in records)
