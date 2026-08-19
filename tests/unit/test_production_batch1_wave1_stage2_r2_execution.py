from __future__ import annotations

import pytest

from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    _preflight,
)

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_remediation_r2_execution_r1/"
    "stage2_r2_execution_preflight.json"
)


def test_frozen_r2_graph_fails_closed_on_table_evidence_scope_mismatch() -> None:
    result = _preflight()
    assert result["status"] == "input_contract_mismatch"
    assert result["provider_calls"] == 0
    mismatches = [row for row in result["unit_identity"] if not row["evidence_scope_match"]]
    assert [row["stage"] for row in mismatches] == [
        "table_classification",
        "table_classification",
        "table_classification",
    ]
    assert [row["serialized_evidence_count"] for row in mismatches] == [42, 24, 126]
    assert all(row["frozen_evidence_whitelist_count"] == 0 for row in mismatches)
    assert all(row["request_sha_match"] for row in result["unit_identity"])
    assert all(row["cache_key_match"] for row in result["unit_identity"])
