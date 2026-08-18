from __future__ import annotations

from backend.services.literature.patent_stage4b_human_roundtrip import (
    _manual_locator,
    _split_ids,
)


def test_manual_table_locator_requires_page_paragraph_caption_and_values() -> None:
    valid = (
        "人工定位：PDF第10页（说明书7/7页），[0027]表1"
        "“实施例1-实施例3和对比例1-对比例2的性能检测结果”。"
        "列序为：组1、组2。逐行原文值：实施例1=4.5,4.2。"
    )
    locator = _manual_locator(valid)
    assert locator is not None
    assert locator["pdf_page_number"] == 10
    assert locator["paragraph_label"] == "0027"
    assert locator["table_label"] == "表1"
    assert locator["cell_scope"] == "table_level_only"
    assert _manual_locator("PDF第10页，[0027]表1。") is None


def test_split_ids_never_matches_by_quote_text() -> None:
    assert _split_ids("EVD-A; EVD-B,\nEVD-C") == ["EVD-A", "EVD-B", "EVD-C"]
