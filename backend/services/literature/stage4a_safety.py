"""Excel formula-injection guards for Stage 4A workbooks."""

from __future__ import annotations

from typing import Any

_FORMULA_PREFIXES = ("=", "+", "-", "@")


def looks_like_excel_formula(value: Any) -> bool:
    if value is None:
        return False
    text = str(value).lstrip()
    if not text:
        return False
    return text.startswith(_FORMULA_PREFIXES)


def escape_excel_text(value: Any) -> Any:
    """Neutralize externally supplied text that Excel may treat as a formula."""

    if value is None or isinstance(value, (int, float, bool)):
        return value
    text = str(value)
    if text.startswith("'"):
        return text
    stripped = text.lstrip()
    if stripped.startswith(_FORMULA_PREFIXES):
        return f"'{text}"
    return text


def reject_formula_input(value: Any, *, field_name: str) -> str | None:
    """Return an error message when a reviewer cell contains a formula."""

    if value is None:
        return None
    if looks_like_excel_formula(value):
        return f"formula_injection_rejected:{field_name}"
    return None


def cell_contains_formula(cell: Any) -> bool:
    data_type = getattr(cell, "data_type", None)
    if data_type == "f":
        return True
    return looks_like_excel_formula(getattr(cell, "value", None))
