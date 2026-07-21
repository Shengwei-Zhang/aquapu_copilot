from pathlib import Path

from backend.services.literature import human_review_v311


def test_single_review_rule_source() -> None:
    for script in (
        "apply_human_review.py",
        "sync_human_review_log.py",
        "validate_review_workbook.py",
    ):
        source = (Path("scripts") / script).read_text(encoding="utf-8")
        assert "def document_approval_gate" not in source
        assert "def human_review_approval_gate" not in source
    assert callable(human_review_v311.document_approval_gate)
