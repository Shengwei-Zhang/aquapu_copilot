from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v3 import build_v3_report


def test_v3_report_generation(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    packages, cells, completeness = v3_result
    report = build_v3_report(list(packages.values()), cells, completeness)
    acceptance = report["acceptance"]
    assert acceptance["structural_acceptance"] is True
    assert acceptance["semantic_acceptance"] is True
    assert acceptance["gold_acceptance"] is True
    assert acceptance["human_review_acceptance"] is False
    assert acceptance["overall_acceptance"] is False
