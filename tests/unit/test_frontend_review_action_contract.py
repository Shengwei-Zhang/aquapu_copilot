"""Regression coverage for Streamlit review widget identities."""

from frontend.review_action_contract import REVIEW_ACTIONS


def test_review_action_widget_suffixes_are_unique() -> None:
    suffixes = [action.key_suffix for action in REVIEW_ACTIONS]

    assert len(suffixes) == len(set(suffixes))


def test_modified_actions_keep_distinct_widget_identities() -> None:
    modified = [action for action in REVIEW_ACTIONS if action.status == "modified"]

    assert {action.label for action in modified} == {
        "Edit and Approve",
        "Mark as Not Found",
    }
    assert len({action.key_suffix for action in modified}) == 2
