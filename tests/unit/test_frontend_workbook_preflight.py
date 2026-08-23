"""Tests for human-readable workbook preflight presentation."""

from frontend.workbook_preflight import workbook_preflight_view


def test_invalid_preflight_groups_and_locates_issues() -> None:
    view = workbook_preflight_view(
        {
            "valid": False,
            "decision_counts": {"accept": 2, "pending": 1},
            "issues": [
                {
                    "issue_code": "non_human_field_modified",
                    "message": "Samples!G2",
                    "severity": "error",
                    "sheet": "Samples",
                    "row": 2,
                    "column": "raw_unit",
                },
                {
                    "issue_code": "non_human_field_modified",
                    "message": "Samples!G3",
                    "severity": "error",
                    "sheet": "Samples",
                    "row": 3,
                    "column": "raw_unit",
                },
                {
                    "issue_code": "workbook_structure",
                    "message": "manifest_not_hidden",
                    "severity": "warning",
                },
            ],
        }
    )

    assert view["valid"] is False
    assert view["blocking_count"] == 2
    assert view["warning_count"] == 1
    assert view["issue_summary_rows"][0] == {
        "category": "Protected source/entity field changed",
        "issue_code": "non_human_field_modified",
        "count": 2,
    }
    assert view["issue_detail_rows"][0]["location"] == "Samples!G2"
    assert view["decision_rows"][-1] == {"decision": "pending", "count": 1}


def test_valid_preflight_has_no_blockers_and_complete_decision_rows() -> None:
    view = workbook_preflight_view(
        {"valid": True, "decision_counts": {"accept": 4}, "issues": []}
    )

    assert view["valid"] is True
    assert view["blocking_count"] == 0
    assert view["issue_summary_rows"] == []
    assert view["decision_rows"] == [
        {"decision": "accept", "count": 4},
        {"decision": "correct", "count": 0},
        {"decision": "reject", "count": 0},
        {"decision": "defer", "count": 0},
        {"decision": "pending", "count": 0},
    ]
