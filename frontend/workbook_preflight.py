"""Presentation helpers for literature workbook preflight results."""

from __future__ import annotations

from collections import Counter
from typing import Any

_DECISION_ORDER = ("accept", "correct", "reject", "defer", "pending")

_ISSUE_LABELS = {
    "workbook_structure": "Workbook layout changed",
    "non_human_field_modified": "Protected source/entity field changed",
    "llm_suggestion_modified": "Read-only AI suggestion changed",
    "formula_error": "Excel formula error",
    "invalid_review_decision": "Unsupported review decision",
    "correct_missing_replacement_evidence": "Correction lacks replacement evidence",
    "invalid_replacement_evidence": "Replacement evidence is invalid",
    "unknown_replacement_evidence": "Replacement evidence is unknown",
    "invalid_corrected_sample_id": "Corrected Sample ID is invalid",
    "invalid_corrected_test_method_id": "Corrected TestMethod ID is invalid",
    "invalid_corrected_series_id": "Corrected ExperimentSeries ID is invalid",
    "invalid_corrected_field_code": "Corrected field code is invalid",
    "invalid_corrected_unit": "Corrected unit is invalid",
    "human_decision_dependency_conflict": "Human decision dependency conflict",
    "human_decision_release_conflict": "Formal release dependency conflict",
    "missing_fact_procedure_deps": "Procedure candidate needs sample assignment",
}


def _label(issue_code: str) -> str:
    return _ISSUE_LABELS.get(issue_code, issue_code.replace("_", " ").capitalize())


def workbook_preflight_view(report: dict[str, Any]) -> dict[str, Any]:
    """Return stable, human-readable rows for a workbook preflight response."""

    raw_issues = report.get("issues")
    issues = [item for item in raw_issues if isinstance(item, dict)] if isinstance(
        raw_issues, list
    ) else []
    issue_counts = Counter(str(item.get("issue_code") or "unspecified_issue") for item in issues)
    severity_counts = Counter(str(item.get("severity") or "error") for item in issues)

    summary_rows = [
        {
            "category": _label(code),
            "issue_code": code,
            "count": count,
        }
        for code, count in sorted(issue_counts.items(), key=lambda item: (-item[1], item[0]))
    ]
    detail_rows = []
    for item in issues:
        sheet = str(item.get("sheet") or "")
        row = item.get("row")
        location = str(item.get("message") or "")
        if sheet and row and not location:
            location = f"{sheet}, row {row}"
        detail_rows.append(
            {
                "severity": str(item.get("severity") or "error"),
                "category": _label(str(item.get("issue_code") or "unspecified_issue")),
                "location": location,
                "sheet": sheet,
                "row": row or "",
                "column": str(item.get("column") or ""),
            }
        )

    raw_decisions = report.get("decision_counts")
    decisions = raw_decisions if isinstance(raw_decisions, dict) else {}
    decision_rows = [
        {"decision": decision, "count": int(decisions.get(decision, 0) or 0)}
        for decision in _DECISION_ORDER
    ]
    return {
        "valid": bool(report.get("valid")),
        "blocking_count": severity_counts.get("error", 0),
        "warning_count": severity_counts.get("warning", 0),
        "issue_summary_rows": summary_rows,
        "issue_detail_rows": detail_rows,
        "decision_rows": decision_rows,
    }
