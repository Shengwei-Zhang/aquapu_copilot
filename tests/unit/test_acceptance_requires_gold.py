from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_export_v3 import build_v3_report


def test_acceptance_requires_gold(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> None:
    packages, cells, completeness = v3_result
    chinese = packages["LIT-BF8CB545F1A3"]
    chinese.gold_validation[0].passed = False
    report = build_v3_report(list(packages.values()), cells, completeness)
    assert report["acceptance"]["gold_acceptance"] is False
    assert report["acceptance"]["pilot_machine_ready"] is False
    chinese.gold_validation[0].passed = True
