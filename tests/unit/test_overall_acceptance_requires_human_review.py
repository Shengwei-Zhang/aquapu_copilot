from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v3 import build_v3_report


def test_overall_acceptance_requires_human_review(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    packages, cells, completeness = v3_result
    report = build_v3_report(list(packages.values()), cells, completeness)
    assert report["acceptance"]["pilot_machine_ready"] is True
    assert report["acceptance"]["human_review_acceptance"] is False
    assert report["acceptance"]["overall_acceptance"] is False
    assert report["acceptance"]["all_acceptance_checks_passed"] is False
