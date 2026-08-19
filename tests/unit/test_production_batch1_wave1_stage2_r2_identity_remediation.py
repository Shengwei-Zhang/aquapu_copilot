from __future__ import annotations

import pytest

from backend.core.config import Settings
from backend.services.literature.production_batch1_wave1_stage2_r2_execution import (
    APPROVED_CUMULATIVE_CAP,
    APPROVED_R2_CAP,
    EXPECTED_REQUEST_SET_SHA,
    EXPECTED_TEMPLATE_SET_SHA,
)
from backend.services.literature.production_batch1_wave1_stage2_r2_identity_remediation import (
    _build,
    _root,
    _stable_payload,
)

pytestmark = pytest.mark.artifact_data(
    "data/real_data/literature/11_scale_readiness/"
    "production_batch1_wave1_stage2_remediation_r2_execution_r1/"
    "stage2_r2_execution_preflight.json"
)


def _remediation_build() -> dict[str, object]:
    return _build(Settings(project_root=_root()))


def test_identity_remediation_only_closes_three_table_evidence_scopes() -> None:
    build = _remediation_build()
    migrations = build["migrations"]
    changed = [row for row in migrations if row["metadata_changed"]]

    assert [row["execution_id"] for row in changed] == [
        "PB1-W1-S2R2-TABLE-55EAEB051DF2B7BFCD04",
        "PB1-W1-S2R2-TABLE-CDF6B0DBD19CC57452B7",
        "PB1-W1-S2R2-TABLE-7010401EA08C0E4312A3",
    ]
    assert [row["new_evidence_scope_count"] for row in changed] == [42, 24, 126]
    assert sum(len(row["added_evidence_ids"]) for row in changed) == 192
    assert all(row["old_evidence_scope_count"] == 0 for row in changed)
    assert all(row["removed_evidence_ids"] == [] for row in changed)


def test_identity_remediation_preserves_request_and_execution_identity() -> None:
    build = _remediation_build()
    plan = build["plan"]
    migrations = build["migrations"]

    assert plan["provider_ready_request_set_sha256"] == EXPECTED_REQUEST_SET_SHA
    assert plan["template_request_set_sha256"] == EXPECTED_TEMPLATE_SET_SHA
    assert plan["canonical_request_changes"] == 0
    assert plan["cache_key_changes"] == 0
    assert plan["route_changes"] == 0
    assert plan["thinking_changes"] == 0
    assert plan["target_changes"] == 0
    assert plan["dependency_changes"] == 0
    assert all(not row["request_bytes_changed"] for row in migrations)
    assert all(not row["semantic_payload_changed"] for row in migrations)


def test_identity_remediation_rebinds_without_expanding_budget() -> None:
    build = _remediation_build()
    budget = build["budget"]

    assert budget["status"] == "awaiting_explicit_execution_identity_approval"
    assert budget["approved_cumulative_hard_limits"] == APPROVED_CUMULATIVE_CAP
    assert budget["approved_r2_incremental_hard_limits"] == APPROVED_R2_CAP
    assert budget["numeric_budget_changed"] is False
    assert budget["formal_provider_calls"] == 13
    assert budget["maximum_attempts"] == 19
    assert budget["provider_calls"] == 0


def test_identity_remediation_is_three_build_stable() -> None:
    builds = [_remediation_build() for _ in range(3)]

    assert _stable_payload(builds[0]) == _stable_payload(builds[1])
    assert _stable_payload(builds[1]) == _stable_payload(builds[2])
