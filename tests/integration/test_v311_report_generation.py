from backend.services.literature.unified_export_v311 import (
    build_v311_report,
)


def test_v311_report_generation(v311_packages: dict) -> None:
    report = build_v311_report(list(v311_packages.values()))
    acceptance = report["acceptance"]
    assert acceptance["pilot_machine_ready"] is True
    assert acceptance["pilot_human_approved"] is False
    assert acceptance["overall_acceptance"] is False
    assert acceptance["gold_assertions_passed"] == 179
    assert acceptance["gold_assertions_total"] == 179
    assert acceptance["unsupported_field_count"] == 0
