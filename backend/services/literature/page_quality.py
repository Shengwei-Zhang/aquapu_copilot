"""Deterministic page-text quality scoring and OCR requirement decisions."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence

from backend.domain.literature_v2 import (
    OCRDecision,
    OCRStatus,
    PageQualityConfig,
    PageQualityIssue,
    PageQualityIssueType,
    PageQualityMetrics,
    PageTextSource,
)

_CJK = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LANGUAGE_CHAR = re.compile(r"[A-Za-z0-9\u3400-\u4dbf\u4e00-\u9fff]")
_COMMON_PUNCTUATION = set(".,;:!?()[]{}<>/%+-_=·—–，。；：！？（）【】《》、℃°'\"")


def assess_page_quality(
    text: str,
    config: PageQualityConfig,
    *,
    block_bboxes: Sequence[Sequence[float]] = (),
    page_width: float | None = None,
) -> tuple[PageQualityMetrics, list[PageQualityIssue]]:
    """Return deterministic quality metrics without modifying source text."""

    characters = list(text)
    total = len(characters)
    non_whitespace = [character for character in characters if not character.isspace()]
    meaningful = sum(bool(_LANGUAGE_CHAR.fullmatch(character)) for character in non_whitespace)
    replacements = text.count("\ufffd")
    whitespace = sum(character.isspace() for character in characters)
    suspicious = sum(
        not character.isalnum()
        and not _CJK.fullmatch(character)
        and not character.isspace()
        and character not in _COMMON_PUNCTUATION
        for character in characters
    )
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    short_lines = [line for line in lines if len(line) <= 20]
    fragmented_lines = [
        line
        for line in lines
        if len(line) <= 35 and not line.endswith((".", "。", ";", "；", ":", "：", "?", "？", "!"))
    ]
    line_counts = Counter(lines)
    duplicate_lines = sum(count - 1 for count in line_counts.values() if count > 1)
    estimated_columns = _estimated_columns(block_bboxes, page_width)
    native_char_count = len(text.strip())
    replacement_ratio = _ratio(replacements, max(total, 1))
    language_ratio = _ratio(meaningful, max(len(non_whitespace), 1))
    fragmented_ratio = _ratio(len(fragmented_lines), max(len(lines), 1))
    suspicious_ratio = _ratio(suspicious, max(total, 1))
    has_text = bool(text.strip())
    likely_scanned = not has_text or native_char_count < config.minimum_native_characters
    likely_garbled = (
        replacement_ratio > config.maximum_replacement_character_ratio
        or (has_text and language_ratio < config.minimum_alphanumeric_or_cjk_ratio)
        or suspicious_ratio > 0.25
    )
    likely_two_column = estimated_columns >= 2
    metrics = PageQualityMetrics(
        native_char_count=native_char_count,
        replacement_character_ratio=replacement_ratio,
        alphanumeric_or_cjk_ratio=language_ratio,
        whitespace_ratio=_ratio(whitespace, max(total, 1)),
        short_line_ratio=_ratio(len(short_lines), max(len(lines), 1)),
        fragmented_line_ratio=fragmented_ratio,
        duplicate_line_ratio=_ratio(duplicate_lines, max(len(lines), 1)),
        suspicious_symbol_ratio=suspicious_ratio,
        estimated_column_count=estimated_columns,
        has_text=has_text,
        likely_scanned=likely_scanned,
        likely_garbled=likely_garbled,
        likely_two_column=likely_two_column,
    )
    issues: list[PageQualityIssue] = []
    if config.flag_empty_page and not has_text:
        issues.append(_issue(PageQualityIssueType.EMPTY_PAGE, "Page contains no native text."))
    if has_text and native_char_count < config.minimum_native_characters:
        issues.append(
            _issue(
                PageQualityIssueType.TOO_LITTLE_TEXT,
                "Native text is below the configured character threshold.",
                "native_char_count",
                native_char_count,
                config.minimum_native_characters,
            )
        )
    if likely_scanned:
        issues.append(
            _issue(
                PageQualityIssueType.SUSPECTED_SCAN,
                "Page may require OCR because native text is absent or sparse.",
            )
        )
    if replacement_ratio > config.maximum_replacement_character_ratio:
        issues.append(
            _issue(
                PageQualityIssueType.REPLACEMENT_CHARACTERS,
                "Replacement-character ratio exceeds the configured threshold.",
                "replacement_character_ratio",
                replacement_ratio,
                config.maximum_replacement_character_ratio,
            )
        )
    if has_text and language_ratio < config.minimum_alphanumeric_or_cjk_ratio:
        issues.append(
            _issue(
                PageQualityIssueType.LOW_LANGUAGE_CONTENT,
                "Alphanumeric or CJK content ratio is too low.",
                "alphanumeric_or_cjk_ratio",
                language_ratio,
                config.minimum_alphanumeric_or_cjk_ratio,
            )
        )
    if fragmented_ratio > config.maximum_fragmented_line_ratio:
        issues.append(
            _issue(
                PageQualityIssueType.FRAGMENTED_LINES,
                "Fragmented-line ratio exceeds the configured threshold.",
                "fragmented_line_ratio",
                fragmented_ratio,
                config.maximum_fragmented_line_ratio,
            )
        )
    if duplicate_lines:
        issues.append(
            _issue(
                PageQualityIssueType.DUPLICATE_HEADERS,
                "Repeated lines may represent duplicated headers or footers.",
                "duplicate_line_ratio",
                metrics.duplicate_line_ratio,
                0,
            )
        )
    if config.flag_suspected_two_column and likely_two_column:
        issues.append(
            _issue(
                PageQualityIssueType.SUSPECTED_TWO_COLUMN,
                "Layout blocks suggest a two-column reading-order risk.",
                "estimated_column_count",
                estimated_columns,
                1,
            )
        )
    return metrics, issues


def decide_ocr(
    metrics: PageQualityMetrics,
    *,
    adapter_available: bool,
    enabled: bool,
) -> OCRDecision:
    """Declare OCR need without fabricating an OCR attempt or result."""

    required = metrics.likely_scanned or metrics.likely_garbled
    selected = PageTextSource.NATIVE if metrics.has_text else PageTextSource.NONE
    if not required:
        return OCRDecision(
            required=False,
            adapter_available=adapter_available,
            status=OCRStatus.NOT_REQUIRED,
            selected_source=selected,
        )
    reason = "native_text_missing_or_low_quality"
    if not adapter_available:
        return OCRDecision(
            required=True,
            reason=reason,
            adapter_available=False,
            attempted=False,
            status=OCRStatus.REQUIRED_UNAVAILABLE,
            selected_source=selected,
            warnings=["OCR is required but no adapter is available."],
        )
    if not enabled:
        return OCRDecision(
            required=True,
            reason=reason,
            adapter_available=True,
            attempted=False,
            status=OCRStatus.DISABLED,
            selected_source=selected,
            warnings=["OCR adapter is available but explicitly disabled."],
        )
    return OCRDecision(
        required=True,
        reason=reason,
        adapter_available=True,
        attempted=False,
        status=OCRStatus.PENDING,
        selected_source=selected,
    )


def parser_error_issue(message: str) -> PageQualityIssue:
    return _issue(PageQualityIssueType.PARSER_ERROR, message)


def unsupported_encoding_issue(message: str) -> PageQualityIssue:
    return _issue(PageQualityIssueType.UNSUPPORTED_ENCODING, message)


def _estimated_columns(
    bboxes: Sequence[Sequence[float]],
    page_width: float | None,
) -> int:
    if not bboxes or not page_width or page_width <= 0:
        return 1
    centers = [(float(box[0]) + float(box[2])) / 2 for box in bboxes if len(box) >= 4]
    left = sum(center < page_width * 0.45 for center in centers)
    right = sum(center > page_width * 0.55 for center in centers)
    return 2 if left >= 2 and right >= 2 else 1


def _issue(
    issue_type: PageQualityIssueType,
    message: str,
    metric_name: str | None = None,
    observed: float | int | bool | None = None,
    threshold: float | int | bool | None = None,
) -> PageQualityIssue:
    return PageQualityIssue(
        issue_type=issue_type,
        message=message,
        metric_name=metric_name,
        observed_value=observed,
        threshold=threshold,
    )


def _ratio(numerator: int, denominator: int) -> float:
    return min(1.0, max(0.0, numerator / denominator))
