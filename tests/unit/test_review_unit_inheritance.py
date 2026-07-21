from backend.services.literature.human_review_v311 import (
    build_review_workbook_rows,
)


def test_review_unit_inheritance(v311_packages: dict) -> None:
    rows = build_review_workbook_rows(list(v311_packages.values()))
    inherited = [
        row
        for row in rows["Measurement_Detail"]
        if not row["direct_review_required"]
    ]
    assert inherited
    assert all(
        row["review_inheritance_source_type"] == "Table"
        and row["review_inheritance_source_id"]
        for row in inherited
    )
