from backend.domain.unified_extraction_schemas import DocumentPackage, HumanReviewState


def test_required_review_items_are_queued(
    v2_packages: dict[str, DocumentPackage],
) -> None:
    decisions = [
        decision for package in v2_packages.values() for decision in package.review_decisions
    ]
    issue_types = {decision.issue_type for decision in decisions}
    assert "system_generated_sample_labels" in issue_types
    assert "missing_supporting_information" in issue_types
    assert all(
        decision.human_review_status == HumanReviewState.NOT_REVIEWED for decision in decisions
    )
