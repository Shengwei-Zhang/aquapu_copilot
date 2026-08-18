"""Native-text-only preflight for Stage 4B-1 heterogeneous pilots."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any, cast

import pymupdf

from backend.domain.literature_stage4b1 import NativeTextPreflightReport, PreflightStatus
from backend.domain.literature_v2 import PageQualityConfig
from backend.services.literature.page_quality import assess_page_quality
from backend.services.literature.parsers.base import sha256_file

_CRITICAL = re.compile(
    r"(实施例|对比例|具体实施方式|实验|制备|测试|结果与讨论|本章小结)",
)


def run_native_text_preflight(
    *,
    document_id: str,
    pdf_path: Path,
    quality_config: PageQualityConfig | None = None,
    allow_empty_front_back: bool = True,
) -> NativeTextPreflightReport:
    """Reject OCR-required / unscannable critical pages with provider_calls=0."""

    config = quality_config or PageQualityConfig()
    issues: list[str] = []
    if not pdf_path.is_file():
        return NativeTextPreflightReport(
            document_id=document_id,
            status=PreflightStatus.FAILED,
            native_text=False,
            ocr_required=True,
            ocr_status="required_unavailable",
            issues=[f"missing pdf: {pdf_path}"],
        )
    try:
        document = pymupdf.open(pdf_path)  # type: ignore[no-untyped-call]
    except Exception as exc:  # noqa: BLE001
        return NativeTextPreflightReport(
            document_id=document_id,
            status=PreflightStatus.FAILED,
            native_text=False,
            ocr_required=True,
            ocr_status="required_unavailable",
            issues=[f"pdf open failed: {exc}"],
        )

    empty: list[int] = []
    low: list[int] = []
    critical: list[int] = []
    critical_bad: list[int] = []
    total_chars = 0
    locator_ok = True
    for index, page in enumerate(cast(Iterable[Any], document)):
        text = page.get_text("text") or ""
        metrics, page_issues = assess_page_quality(text, config)
        total_chars += metrics.native_char_count
        if metrics.native_char_count == 0:
            empty.append(index)
        elif metrics.native_char_count < config.minimum_native_characters:
            low.append(index)
        if _CRITICAL.search(text):
            critical.append(index)
            # TOC/dot-leader pages often trip low language-ratio "garbled" while
            # still having abundant native CJK text — only fail true text absence.
            scanned = metrics.likely_scanned
            too_short = metrics.native_char_count < config.minimum_native_characters
            replacements = (
                metrics.replacement_character_ratio
                > config.maximum_replacement_character_ratio
            )
            weak_garbled = (
                metrics.likely_garbled
                and metrics.native_char_count < config.minimum_native_characters * 10
            )
            if scanned or too_short or replacements or weak_garbled:
                critical_bad.append(index)
        # block/locator availability: require at least some extractable words
        words = page.get_text("words") or []
        if metrics.has_text and not words:
            locator_ok = False
        for issue in page_issues:
            if issue.issue_type.value in {"suspected_scan", "replacement_characters"}:
                issues.append(f"page {index}: {issue.issue_type.value}")

    page_count = len(document)
    # Allow blank cover/back matter only.
    ignorable_empty = set()
    if allow_empty_front_back and page_count > 2:
        ignorable_empty = {0, page_count - 1}
    actionable_empty = [i for i in empty if i not in ignorable_empty]
    actionable_low = [i for i in low if i not in ignorable_empty]
    # Cover/back suspected_scan notes are informational only.
    issues = [
        issue
        for issue in issues
        if not any(issue.startswith(f"page {idx}:") for idx in ignorable_empty)
    ]

    critical_ok = bool(critical) and not critical_bad
    if not critical:
        # Patents/theses should expose experiment sections; if none matched, still
        # require that mid-body pages have text.
        mid = list(range(page_count // 4, max(page_count // 4 + 1, (3 * page_count) // 4)))
        mid_bad = [i for i in mid if i in empty or i in low]
        critical = mid
        critical_ok = not mid_bad
        critical_bad = mid_bad

    unsupported = bool(actionable_empty or critical_bad or not critical_ok or total_chars < 500)
    status = (
        PreflightStatus.UNSUPPORTED_FOR_CURRENT_PILOT
        if unsupported
        else PreflightStatus.READY
    )
    if unsupported:
        issues.append("native-text critical pages insufficient; OCR disabled for Stage 4B-1")

    return NativeTextPreflightReport(
        document_id=document_id,
        status=status,
        native_text=not unsupported,
        # Stage 4B-1 never enables OCR — unsupported docs stay OCR-disabled.
        ocr_required=False,
        ocr_status="not_required" if not unsupported else "required_unavailable",
        page_count=page_count,
        total_native_characters=total_chars,
        empty_page_indexes=empty,
        low_text_page_indexes=low,
        critical_page_indexes=critical,
        critical_pages_ok=critical_ok,
        locator_available=locator_ok and total_chars > 0,
        provider_calls=0,
        issues=issues,
        details={
            "source_hash": sha256_file(pdf_path),
            "actionable_empty_pages": actionable_empty,
            "actionable_low_pages": actionable_low,
            "critical_bad_pages": critical_bad,
            "ignorable_empty_pages": sorted(ignorable_empty),
        },
    )
