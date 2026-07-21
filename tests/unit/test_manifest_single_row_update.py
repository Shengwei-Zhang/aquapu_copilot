import csv

from backend.services.literature.single_document_pipeline import (
    update_manifest_row_atomic,
)


def test_manifest_update_changes_only_target_row(tmp_path) -> None:
    path = tmp_path / "batch.csv"
    fields = ("document_id", "processing_status")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(
            [
                {"document_id": "DOC-1", "processing_status": "selected"},
                {"document_id": "DOC-2", "processing_status": "selected"},
            ]
        )

    changed = update_manifest_row_atomic(
        path,
        "DOC-1",
        {"processing_status": "planned", "run_id": "RUN-1"},
    )
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    assert changed is True
    assert rows[0]["processing_status"] == "planned"
    assert rows[1]["processing_status"] == "selected"
    assert rows[1]["run_id"] == ""
