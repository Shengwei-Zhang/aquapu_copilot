from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.services.literature.production_batch1_wave1_stage2_transport_recovery_r3 import (
    EXPECTED,
    _root,
    preflight,
)

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_transport_recovery_r3_identity_corrected/"
    "stage2_r3_execution_results.json"
)


def _read_json(path: Path) -> dict[str, object]:
    value = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(value, dict)
    return value


def test_r3_offline_preflight_binds_all_requests() -> None:
    result = preflight(include_network=False)
    identity = result["request_identity"]
    assert isinstance(identity, dict)
    assert identity["request_count"] == 13
    assert identity["request_set_sha256"] == EXPECTED["request_set"]
    assert identity["all_request_identities_match"] is True
    assert result["provider_calls"] == 0


def test_r3_canonical_results_exclude_superseded_request_identities() -> None:
    root = (
        _root() / "data/real_data/literature/11_scale_readiness/"
        "production_batch1_wave1_stage2_transport_recovery_r3_identity_corrected"
    )
    results = _read_json(root / "stage2_r3_execution_results.json")["results"]
    assert isinstance(results, list)
    assert len(results) == 13
    frozen = {
        json.loads(line)["canonical_request_sha256"]
        for line in (
            _root() / "data/real_data/literature/11_scale_readiness/"
            "production_batch1_wave1_stage2_r2_execution_revision2/"
            "stage2_r2_transport_blocked_matrix.jsonl"
        )
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    }
    assert {row["request_sha256"] for row in results} == frozen


def test_stage3a_zero_request_documents_receive_no_reserve() -> None:
    path = (
        _root() / "data/real_data/literature/11_scale_readiness/"
        "production_batch1_wave1_stage3a_zero_call_plan_r1/"
        "stage3a_budget_proposal_revision1.json"
    )
    budget = _read_json(path)
    per_document = budget["per_document_incremental"]
    assert isinstance(per_document, dict)
    for document_id in ("LIT-839AB8306AF0", "PAT-90CA31F13A9A"):
        row = per_document[document_id]
        assert isinstance(row, dict)
        assert row["max_billable_calls"] == 0
        assert row["max_input_tokens"] == 0
        assert row["max_output_tokens"] == 0
