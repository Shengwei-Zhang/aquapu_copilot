from backend.domain.unified_extraction_schemas import DocumentPackage


def test_process_auxiliary_completeness(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    english = v31_packages["LIT-BCAE462C8926"]
    assert {
        (
            item.composition_completeness,
            item.process_auxiliary_completeness,
            item.batch_reproducibility,
        )
        for item in english.formulation_components
    } == {("full_reported_core", "partial", "partially_reproducible")}
