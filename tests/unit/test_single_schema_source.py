import backend.domain.audit_schemas as audit
from backend.domain.unified_extraction_schemas import HumanReviewState


def test_single_schema_source() -> None:
    assert not hasattr(audit, "AuditHumanReviewStatus")
    assert audit.LLMCallRecord.model_fields[
        "human_review_status"
    ].annotation is HumanReviewState
