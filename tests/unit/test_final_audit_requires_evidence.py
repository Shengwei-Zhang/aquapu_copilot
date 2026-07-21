from backend.domain.audit_schemas import (
    AuditVerdict,
    RawLLMResponse,
)
from backend.services.literature.audit_v311 import (
    build_audit_packets,
    normalize_audit_result,
)


def test_final_audit_requires_evidence(v311_packages: dict) -> None:
    packet = build_audit_packets(
        v311_packages["LIT-BCAE462C8926"]
    )[0]
    result = normalize_audit_result(
        RawLLMResponse(
            audit_verdict="passed",
            evidence_sufficiency="insufficient",
            evidence_support_status="unable_to_determine",
        ),
        packet,
        formal_gold_passed=True,
    )
    assert result.audit_verdict == AuditVerdict.UNABLE_TO_VERIFY
