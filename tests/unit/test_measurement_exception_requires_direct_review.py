from backend.services.literature.human_review_v311 import (
    build_review_workbook_rows,
)


def test_measurement_exception_requires_direct_review(
    v311_packages: dict,
) -> None:
    package = next(iter(v311_packages.values())).model_copy(deep=True)
    measurement = package.measurements[0]
    measurement.evidence.source_quote = None
    rows = build_review_workbook_rows([package])
    detail = next(
        row
        for row in rows["Measurement_Detail"]
        if row["measurement_id"] == measurement.measurement_id
    )
    assert detail["direct_review_required"] is True
    assert detail["review_inheritance_source_id"] is None
