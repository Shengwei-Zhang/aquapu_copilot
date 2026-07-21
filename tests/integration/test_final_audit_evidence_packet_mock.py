from backend.domain.audit_schemas import RawLLMResponse
from backend.services.literature.audit_v311 import (
    build_audit_packets,
    build_rollup_packet,
    deterministic_module_results,
    normalize_audit_result,
)


def test_final_audit_evidence_packet_mock(v311_packages: dict) -> None:
    package = v311_packages["LIT-BF8CB545F1A3"]
    packets = build_audit_packets(package)
    rollup = build_rollup_packet(
        package, packets, deterministic_module_results(packets)
    )
    raw = RawLLMResponse(
        audit_verdict="passed",
        evidence_sufficiency="sufficient",
        evidence_support_status="supported",
        referenced_entity_ids=rollup.entity_ids[:3],
    )
    result = normalize_audit_result(
        raw,
        rollup,
        formal_gold_passed=True,
    )
    assert result.audit_verdict == "passed"
    assert result.gold_validation_status == "passed"
