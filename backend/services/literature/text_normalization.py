"""Traceable deterministic text normalization for V2 source artifacts."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from backend.domain.literature_v2 import TextCorrection

TEXT_NORMALIZATION_RULE_VERSION = "literature-text-normalization-v1"


def normalize_text(
    text: str,
    *,
    document_id: str,
    page_index: int | None,
    block_id: str | None = None,
    normalize_full_width: bool = True,
) -> tuple[str, list[TextCorrection]]:
    """Return cleaned text and a complete ordered correction log."""

    value = text
    corrections: list[TextCorrection] = []
    value = _apply(
        value,
        value.replace("\x00", ""),
        "remove_nul",
        corrections,
        document_id,
        page_index,
        block_id,
    )
    value = _apply(
        value,
        unicodedata.normalize("NFC", value),
        "unicode_nfc",
        corrections,
        document_id,
        page_index,
        block_id,
    )
    if normalize_full_width:
        value = _apply(
            value,
            unicodedata.normalize("NFKC", value),
            "normalize_full_width",
            corrections,
            document_id,
            page_index,
            block_id,
        )
    value = _apply(
        value,
        re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", value),
        "repair_english_line_hyphenation",
        corrections,
        document_id,
        page_index,
        block_id,
    )
    lines = [re.sub(r"[ \t]+", " ", line).rstrip() for line in value.splitlines()]
    normalized_whitespace = "\n".join(lines)
    normalized_whitespace = re.sub(r"\n{3,}", "\n\n", normalized_whitespace).strip()
    value = _apply(
        value,
        normalized_whitespace,
        "normalize_whitespace",
        corrections,
        document_id,
        page_index,
        block_id,
    )
    return value, corrections


def header_footer_candidates(page_texts: Sequence[str]) -> set[str]:
    """Return repeated short lines as candidates; callers decide block labels."""

    if len(page_texts) < 3:
        return set()
    counts: Counter[str] = Counter()
    for text in page_texts:
        counts.update(
            {
                line.strip()
                for line in text.splitlines()
                if line.strip() and len(line.strip()) <= 160
            }
        )
    threshold = max(3, (len(page_texts) + 1) // 2)
    return {line for line, count in counts.items() if count >= threshold}


def _apply(
    before: str,
    after: str,
    correction_type: str,
    corrections: list[TextCorrection],
    document_id: str,
    page_index: int | None,
    block_id: str | None,
) -> str:
    if before == after:
        return before
    corrections.append(
        TextCorrection(
            document_id=document_id,
            page_index=page_index,
            block_id=block_id,
            correction_type=correction_type,
            before=before,
            after=after,
            rule_version=TEXT_NORMALIZATION_RULE_VERSION,
        )
    )
    return after
