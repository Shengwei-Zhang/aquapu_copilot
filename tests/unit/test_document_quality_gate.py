from backend.domain.single_document_pipeline import (
    DocumentQualityMetrics,
    StageStatus,
)
from backend.services.literature.document_quality_gate import (
    DocumentQualityGate,
)


def test_document_quality_gate_separates_hard_failures_and_review_queue() -> None:
    gate = DocumentQualityGate()
    failed = gate.evaluate(
        document_id="DOC-1",
        metrics=DocumentQualityMetrics(duplicate_primary_keys=1),
    )
    review = gate.evaluate(
        document_id="DOC-2",
        metrics=DocumentQualityMetrics(unable_to_verify=True),
    )

    assert failed.status == StageStatus.FAILED
    assert failed.passed is False
    assert failed.hard_failures == ["duplicate_primary_keys"]
    assert review.status == StageStatus.PASSED_WITH_WARNINGS
    assert review.passed is True
    assert review.review_queue_items == ["unable_to_verify"]
