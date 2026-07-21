from backend.services.literature.unified_export_v311 import (
    CHINESE_ID,
    ENGLISH_ID,
    build_v311_report,
)


def test_report_document_scope(v311_packages: dict) -> None:
    report = build_v311_report(list(v311_packages.values()))
    assert set(report["documents"][CHINESE_ID]["checks"]) != set(
        report["documents"][ENGLISH_ID]["checks"]
    )
    assert all(
        item["document_id"] == document_id
        for document_id, document in report["documents"].items()
        for item in document["check_results"]
    )
