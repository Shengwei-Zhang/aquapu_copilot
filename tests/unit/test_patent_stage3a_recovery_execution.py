import httpx
import pytest

from backend.services.literature.patent_stage3a_recovery_execution import (
    APPROVED_EVIDENCE_IDS,
    PatentRecoveryExecutionError,
    validate_inheritance_response,
)
from backend.services.literature.patent_stage3a_recovery_planner import (
    PatentInheritanceDecision,
    PatentInheritanceResponse,
)
from backend.services.literature.transport_retry import classify_transport_error


def _response() -> PatentInheritanceResponse:
    return PatentInheritanceResponse(
        decisions=[
            PatentInheritanceDecision(
                evidence_id=evidence_id,
                disposition="supports_existing_candidate",
                inherited_from_example="实施例1",
                overrides=["S7 additive"],
                unchanged_fields=["all other steps and parameters"],
                evidence_ids=[evidence_id],
                reason="Explicit comparative-example inheritance.",
                confidence=0.9,
            )
            for evidence_id in sorted(APPROVED_EVIDENCE_IDS)
        ]
    )


def test_inheritance_response_requires_exact_evidence_coverage() -> None:
    validate_inheritance_response(_response(), allowed_candidate_ids=set())


def test_out_of_scope_evidence_fails_closed() -> None:
    response = _response()
    response.decisions[0].evidence_ids.append("EVD-OUTSIDE")

    with pytest.raises(PatentRecoveryExecutionError):
        validate_inheritance_response(response, allowed_candidate_ids=set())


def test_read_timeout_is_transport_retryable() -> None:
    retryable, reason = classify_transport_error(httpx.ReadTimeout("slow"))

    assert retryable is True
    assert reason == "ReadTimeout"
