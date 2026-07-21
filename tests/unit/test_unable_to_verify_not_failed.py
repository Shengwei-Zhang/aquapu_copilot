from backend.domain.audit_schemas import AuditVerdict, RawLLMResponse
from backend.services.literature.audit_v311 import (
    build_audit_packets,
    normalize_audit_result,
)


def test_unable_to_verify_not_failed(v311_packages: dict) -> None:
    packet = build_audit_packets(
        v311_packages["LIT-BF8CB545F1A3"]
    )[0]
    result = normalize_audit_result(
        RawLLMResponse(
            audit_verdict="failed",
            evidence_sufficiency="insufficient",
            evidence_support_status="unsupported",
        ),
        packet,
        formal_gold_passed=True,
    )
    assert result.audit_verdict == AuditVerdict.UNABLE_TO_VERIFY
