"""Deterministic page-quality and correction-log tests."""

from backend.domain.literature_v2 import (
    OCRStatus,
    PageQualityConfig,
    PageQualityIssueType,
    PageTextSource,
)
from backend.services.literature.page_quality import assess_page_quality, decide_ocr
from backend.services.literature.text_normalization import normalize_text


def test_empty_page_requires_unavailable_ocr() -> None:
    metrics, issues = assess_page_quality("", PageQualityConfig())
    decision = decide_ocr(metrics, adapter_available=False, enabled=False)

    assert metrics.likely_scanned
    assert {issue.issue_type for issue in issues} >= {
        PageQualityIssueType.EMPTY_PAGE,
        PageQualityIssueType.SUSPECTED_SCAN,
    }
    assert decision.required
    assert not decision.attempted
    assert decision.status == OCRStatus.REQUIRED_UNAVAILABLE
    assert decision.selected_source == PageTextSource.NONE


def test_replacement_characters_flag_garbled_text() -> None:
    text = "Synthetic text " * 10 + "\ufffd" * 10
    metrics, issues = assess_page_quality(text, PageQualityConfig())

    assert metrics.likely_garbled
    assert PageQualityIssueType.REPLACEMENT_CHARACTERS in {issue.issue_type for issue in issues}


def test_bbox_clusters_flag_two_column_risk() -> None:
    text = "\n".join(f"Line {index} contains synthetic language." for index in range(8))
    bboxes = [
        [40, 40, 220, 80],
        [40, 100, 220, 140],
        [340, 40, 540, 80],
        [340, 100, 540, 140],
    ]

    metrics, issues = assess_page_quality(
        text,
        PageQualityConfig(),
        block_bboxes=bboxes,
        page_width=600,
    )

    assert metrics.estimated_column_count == 2
    assert metrics.likely_two_column
    assert PageQualityIssueType.SUSPECTED_TWO_COLUMN in {issue.issue_type for issue in issues}


def test_normalization_preserves_input_and_logs_each_change() -> None:
    raw = "ＡＢＣ\x00 hyphen-\nated   text"

    cleaned, corrections = normalize_text(
        raw,
        document_id="UNK-12AB34CD56EF",
        page_index=0,
    )

    assert raw == "ＡＢＣ\x00 hyphen-\nated   text"
    assert cleaned == "ABC hyphenated text"
    assert {item.correction_type for item in corrections} >= {
        "remove_nul",
        "normalize_full_width",
        "repair_english_line_hyphenation",
        "normalize_whitespace",
    }
    assert corrections[-1].after == cleaned
