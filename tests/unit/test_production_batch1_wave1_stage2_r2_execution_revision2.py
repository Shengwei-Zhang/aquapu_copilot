from __future__ import annotations

import pytest

from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    EXPECTED_REQUEST_SET_SHA,
    EXPECTED_TEMPLATE_SET_SHA,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_execution_revision2 import (
    EXPECTED_CONTRACT_SET_SHA,
    _preflight,
)

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_r2_execution_identity_revision1/"
    "artifact_manifest.json"
)


def test_corrected_revision2_preflight_is_valid_without_provider_calls() -> None:
    result = _preflight()

    assert result["status"] == "valid_awaiting_explicit_execution_approval"
    assert result["mismatches"] == []
    assert result["provider_calls"] == 0
    assert result["mock_calls"] == 0
    assert result["fallback_calls"] == 0
    assert result["ocr_calls"] == 0
    assert result["run_locks"] == []


def test_corrected_revision2_preflight_closes_all_request_evidence_scopes() -> None:
    result = _preflight()
    rows = result["unit_identity"]

    assert len(rows) == 13
    assert all(row["evidence_scope_match"] for row in rows)
    assert all(row["request_sha_match"] for row in rows)
    assert all(row["cache_key_match"] for row in rows)
    assert all(row["route_match"] for row in rows)
    assert all(row["thinking_match"] for row in rows)
    assert result["provider_ready_request_set_sha256"] == EXPECTED_REQUEST_SET_SHA
    assert result["template_request_set_sha256"] == EXPECTED_TEMPLATE_SET_SHA
    assert result["corrected_execution_contract_set_sha256"] == EXPECTED_CONTRACT_SET_SHA


def test_corrected_revision2_preflight_preserves_frozen_graph_shape() -> None:
    result = _preflight()

    assert result["unit_count"] == 16
    assert result["provider_ready_unit_count"] == 10
    assert result["conditional_template_count"] == 3
    assert result["python_only_unit_count"] == 3
