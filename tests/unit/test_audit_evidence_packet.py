from backend.services.literature.audit_v311 import build_audit_packets


def test_audit_evidence_packet(v311_packages: dict) -> None:
    packets = build_audit_packets(v311_packages["LIT-BF8CB545F1A3"])
    assert len(packets) == 6
    series = next(item for item in packets if item.audit_scope == "experiment_series")
    assert series.entity_count > 0
    assert series.evidence_samples
    assert series.gold_assertion_samples
    measurements = next(item for item in packets if item.audit_scope == "measurements")
    assert all(
        sum(
            sample.get("table_id") == table_id
            for sample in measurements.evidence_samples
        )
        >= 2
        for table_id in measurements.source_table_ids
    )
