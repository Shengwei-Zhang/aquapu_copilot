from backend.services.literature.human_review_v311 import (
    human_review_approval_gate,
)


def test_human_review_approval_gate() -> None:
    rows = [
        {
            "entity_type": "Measurement",
            "review_priority": "P0",
            "review_status": "approved",
        },
        {
            "entity_type": "ProcedureBranch",
            "review_priority": "P0",
            "review_status": "approved",
        },
        {
            "entity_type": "TestMethod",
            "review_priority": "P0",
            "review_status": "approved",
        },
    ]
    assert not human_review_approval_gate(
        rows,
        gold_passed=True,
        unsupported_field_count=0,
        explicit_approval=False,
    )
    assert human_review_approval_gate(
        rows,
        gold_passed=True,
        unsupported_field_count=0,
        explicit_approval=True,
    )
