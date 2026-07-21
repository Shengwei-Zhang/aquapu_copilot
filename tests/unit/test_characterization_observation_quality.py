from backend.domain.unified_extraction_schemas import DocumentPackage


def test_characterization_observation_quality(
    v31_result: tuple[
        dict[str, DocumentPackage],
        dict[str, list[dict[str, object]]],
    ],
) -> None:
    rows = v31_result[1]["observation_quality"]
    assert rows
    assert all(row["valid"] for row in rows)
    assert not any(row["title_fragment"] for row in rows)
