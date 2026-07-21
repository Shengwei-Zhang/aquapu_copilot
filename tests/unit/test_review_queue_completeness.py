from backend.domain.unified_extraction_schemas import DocumentPackage


def test_review_queue_completeness(
    v31_packages: dict[str, DocumentPackage],
) -> None:
    issues = {
        item.issue_type
        for package in v31_packages.values()
        for item in package.review_decisions
    }
    assert {
        "system_generated_sample_labels",
        "missing_supporting_information",
        "suspected_standard_typo",
        "english_auxiliary_materials_partial",
        "formulation_completeness_partial",
        "not_mentioned_negative_labels",
        "system_generated_tga_labels",
        "invalid_characterization_observation",
    } <= issues
