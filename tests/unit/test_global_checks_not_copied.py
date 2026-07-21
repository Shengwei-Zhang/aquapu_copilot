from backend.services.literature.unified_export_v311 import (
    build_v311_report,
)


def test_global_checks_not_copied(v311_packages: dict) -> None:
    report = build_v311_report(list(v311_packages.values()))
    global_codes = {
        item["check_code"] for item in report["global_checks"]
    }
    assert global_codes
    for document in report["documents"].values():
        assert global_codes.isdisjoint(document["checks"])
