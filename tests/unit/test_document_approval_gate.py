from backend.services.literature.human_review_v311 import (
    document_approval_gate,
)


def test_document_approval_gate() -> None:
    assert document_approval_gate(
        machine_ready=True,
        p0_open=0,
        high_risk_issue_count=0,
        document_review_status="approved",
        reviewer="reviewer",
        reviewed_at="2026-07-21",
    )
    assert not document_approval_gate(
        machine_ready=True,
        p0_open=1,
        high_risk_issue_count=0,
        document_review_status="approved",
        reviewer="reviewer",
        reviewed_at="2026-07-21",
    )
