from backend.services.literature.audit_v311 import (
    build_audit_packets,
    build_rollup_packet,
    deterministic_module_results,
)


def test_modular_audit_rollup(v311_packages: dict) -> None:
    package = v311_packages["LIT-BCAE462C8926"]
    packets = build_audit_packets(package)
    modules = deterministic_module_results(packets)
    rollup = build_rollup_packet(package, packets, modules)
    assert rollup.audit_scope == "final_document_rollup"
    assert len(modules) == 6
    assert len(rollup.previous_llm_audit_results) == 6
    assert rollup.gold_assertion_samples
    assert rollup.review_queue_items
