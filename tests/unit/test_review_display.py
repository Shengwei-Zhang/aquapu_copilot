"""Review workspace presentation remains readable and evidence scoped."""

from frontend.review_display import (
    display_value,
    evidence_locators,
    experiment_field_rows,
    metadata_rows,
    page_excerpt,
)


def test_metadata_rows_use_raw_fallback_without_unicode_escaping() -> None:
    artifact = {
        "title": {
            "raw_value": "高亮反光织物",
            "normalized_value": None,
            "confidence": 0.9,
            "status": "validation_error",
            "page_number": 1,
            "table_id": None,
            "source_quote": "高亮反光织物",
            "warnings": ["需要人工复核"],
        },
        "keywords": {
            "raw_value": ["水性聚氨酯", "胶黏剂"],
            "normalized_value": ["水性聚氨酯", "胶黏剂"],
            "confidence": 1,
            "status": "extracted",
            "page_number": 1,
            "table_id": None,
            "source_quote": "关键词：水性聚氨酯；胶黏剂",
            "warnings": [],
        },
    }

    rows = metadata_rows(artifact, ("title", "keywords"))

    assert rows[0]["value"] == "高亮反光织物"
    assert rows[0]["value_source"] == "raw"
    assert rows[0]["warnings"] == "需要人工复核"
    assert rows[1]["value"] == '["水性聚氨酯", "胶黏剂"]'
    assert "\\u" not in rows[1]["value"]
    assert all(isinstance(row["value"], str) for row in rows)


def test_experiment_rows_decode_json_and_evidence_locators_are_explicit() -> None:
    fields = [
        {
            "field_path": "formulation_family",
            "raw_value_json": '"线性 WPU"',
            "normalized_value_json": None,
            "status": "validation_error",
            "confidence": 0.7,
            "page_number": 3,
            "table_id": "TBL-3",
            "source_quote": "线性 WPU 配方",
        },
        {
            "field_path": "substrate_a",
            "raw_value_json": None,
            "normalized_value_json": None,
            "status": "not_found",
            "confidence": 0,
            "page_number": 1,
            "table_id": "TBL-UNBOUND",
            "source_quote": None,
        },
    ]

    rows = experiment_field_rows(fields)
    pages, tables, quotes = evidence_locators(fields)

    assert rows[0]["value"] == "线性 WPU"
    assert rows[1]["value"] == "—"
    assert pages == [3]
    assert tables == ["TBL-3"]
    assert quotes == ["线性 WPU 配方"]


def test_page_excerpt_centers_exact_quote_and_bounds_output() -> None:
    text = f"{'前文' * 1000}关键证据{'后文' * 1000}"

    excerpt = page_excerpt(text, ["关键证据"], limit=800)

    assert "关键证据" in excerpt
    assert len(excerpt) < len(text)
    assert excerpt.startswith("…")
    assert excerpt.endswith("…")


def test_display_value_decodes_nested_json_string_without_mojibake() -> None:
    assert display_value('["中文", "WPU"]') == '["中文", "WPU"]'

