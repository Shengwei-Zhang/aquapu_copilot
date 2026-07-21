from backend.domain.unified_extraction_schemas import DocumentPackage


def test_material_mention_recall(
    v31_result: tuple[
        dict[str, DocumentPackage],
        dict[str, list[dict[str, object]]],
    ],
) -> None:
    rows = v31_result[1]["material_links"]
    assert rows
    assert sum(bool(row["mention_detected"]) for row in rows) / len(rows) >= 0.98
    detected = [row for row in rows if row["mention_detected"]]
    assert sum(bool(row["material_id_resolved"]) for row in detected) / len(detected) >= 0.98
