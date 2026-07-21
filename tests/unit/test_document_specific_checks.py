from backend.services.literature.unified_export_v311 import (
    CHINESE_ID,
    ENGLISH_ID,
    build_v311_report,
)


def test_document_specific_checks(v311_packages: dict) -> None:
    report = build_v311_report(list(v311_packages.values()))
    chinese = set(report["documents"][CHINESE_ID]["checks"])
    english = set(report["documents"][ENGLISH_ID]["checks"])
    assert "figure_5_links_table_3" not in chinese
    assert "ftir_figure_6_1_links_correct" not in english
