"""Presentation-only helpers for the evidence review workspace."""

from __future__ import annotations

import json
import re
from typing import Any

_WHITESPACE = re.compile(r"\s+")


def effective_value(field: dict[str, Any]) -> Any:
    """Prefer a normalized value but retain the extracted raw value as fallback."""

    normalized = field.get("normalized_value")
    return normalized if normalized is not None else field.get("raw_value")


def display_value(value: Any) -> str:
    """Render mixed JSON values as readable UTF-8 text with one stable type."""

    value = _decode_json_string(value)
    if value is None:
        return "—"
    if isinstance(value, str):
        return value
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int | float):
        return str(value)
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "))


def compact_text(value: Any, *, limit: int = 600) -> str:
    """Collapse parser layout whitespace without altering Unicode content."""

    if value in (None, ""):
        return "—"
    text = _WHITESPACE.sub(" ", str(value)).strip()
    if len(text) <= limit:
        return text
    return f"{text[: max(0, limit - 1)].rstrip()}…"


def metadata_rows(
    artifact: dict[str, Any],
    field_names: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Build an Arrow-safe metadata table with explicit value provenance."""

    rows: list[dict[str, Any]] = []
    for name in field_names:
        field = artifact[name]
        normalized = field.get("normalized_value")
        raw = field.get("raw_value")
        rows.append(
            {
                "field": name,
                "value": display_value(effective_value(field)),
                "value_source": (
                    "normalized"
                    if normalized is not None
                    else "raw"
                    if raw is not None
                    else "missing"
                ),
                "confidence": float(field.get("confidence") or 0),
                "status": str(field.get("status") or "unknown"),
                "page": display_value(field.get("page_number")),
                "table_id": display_value(field.get("table_id")),
                "source_quote": compact_text(field.get("source_quote")),
                "warnings": compact_text("; ".join(field.get("warnings") or [])),
            }
        )
    return rows


def experiment_field_rows(fields: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Decode staged JSON columns and retain only review-relevant display fields."""

    rows: list[dict[str, Any]] = []
    for field in fields:
        normalized = _decode_json_string(field.get("normalized_value_json"))
        raw = _decode_json_string(field.get("raw_value_json"))
        rows.append(
            {
                "field": str(field.get("field_path") or field.get("field_id") or "—"),
                "value": display_value(normalized if normalized is not None else raw),
                "value_source": (
                    "normalized"
                    if normalized is not None
                    else "raw"
                    if raw is not None
                    else "missing"
                ),
                "unit": str(
                    field.get("normalized_unit") or field.get("raw_unit") or "—"
                ),
                "status": str(field.get("status") or "unknown"),
                "confidence": float(field.get("confidence") or 0),
                "page": display_value(field.get("page_number")),
                "table_id": display_value(field.get("table_id")),
                "source_quote": compact_text(field.get("source_quote")),
            }
        )
    return rows


def evidence_locators(
    fields: list[dict[str, Any]],
) -> tuple[list[int], list[str], list[str]]:
    """Return only explicitly evidence-bound page, table, and quote locators."""

    page_numbers: set[int] = set()
    table_ids: set[str] = set()
    quotes: list[str] = []
    for field in fields:
        if not field.get("source_quote"):
            continue
        page_number = field.get("page_number")
        if isinstance(page_number, int) and page_number >= 1:
            page_numbers.add(page_number)
        table_id = field.get("table_id")
        if isinstance(table_id, str) and table_id.strip():
            table_ids.add(table_id.strip())
        quote = str(field["source_quote"])
        if quote not in quotes:
            quotes.append(quote)
    return sorted(page_numbers), sorted(table_ids), quotes


def page_excerpt(text: str, source_quotes: list[str], *, limit: int = 3200) -> str:
    """Show a bounded page window around an exact cited quote when possible."""

    for quote in source_quotes:
        position = text.find(quote)
        if position >= 0:
            radius = max(300, limit // 2)
            start = max(0, position - radius)
            end = min(len(text), position + len(quote) + radius)
            prefix = "…\n" if start else ""
            suffix = "\n…" if end < len(text) else ""
            return f"{prefix}{text[start:end].strip()}{suffix}"
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}\n…"


def _decode_json_string(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    stripped = value.strip()
    if not stripped or stripped[0] not in '[{"-0123456789ntf':
        return value
    try:
        return json.loads(stripped)
    except (json.JSONDecodeError, TypeError):
        return value
