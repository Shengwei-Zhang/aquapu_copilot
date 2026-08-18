"""Stable identities for Streamlit literature-review actions."""

from typing import Literal, NamedTuple


class ReviewAction(NamedTuple):
    """One review button with a unique widget identity and persistence status."""

    label: str
    key_suffix: str
    status: str
    value_source: Literal["original", "edited", "none"]


REVIEW_ACTIONS = (
    ReviewAction("Approve", "approve", "approved", "original"),
    ReviewAction("Edit and Approve", "edit-approve", "modified", "edited"),
    ReviewAction("Reject", "reject", "rejected", "none"),
    ReviewAction("Mark as Not Found", "mark-not-found", "modified", "none"),
    ReviewAction("Send for Reprocessing", "reprocess", "needs_reprocessing", "none"),
)
