"""Stage 3A V3 execution-feasibility and split contracts."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.domain.literature_stage3a import CompletenessAuditResponse
from backend.llm.routing import create_routed_executor
from backend.llm.routing.executor import (
    ContextWindowExceeded,
    validate_request_token_limits,
)
from backend.services.literature.stage3a_completeness_v3_execution import (
    _NoCallProvider,
    _task_context,
    build_completeness_execution_request_contract,
)
from backend.services.literature.stage3a_execution_feasibility import (
    ExecutionFeasibilityError,
    _coverage_manifest,
    _make_child_payload,
    _targets_for_parent,
    _validate_provider_ready_units,
    reduce_child_results,
)
from backend.services.literature.stage3a_pipeline import (
    _canonical_json_hash,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        deepseek_routing_config=(PROJECT_ROOT / "config/deepseek_routing.yaml"),
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
        deepseek_max_retries=0,
        deepseek_repair_retries=0,
    )


def _payload() -> dict[str, object]:
    candidates = [
        {
            "candidate_id": "C-1",
            "candidate_type": "measurement",
            "evidence_ids": ["EV-1"],
            "depends_on_candidate_ids": ["DEP-1"],
            "table_id": "T-1",
        },
        {
            "candidate_id": "C-2",
            "candidate_type": "sample_mention",
            "evidence_ids": ["EV-2"],
            "depends_on_candidate_ids": [],
            "table_id": None,
        },
    ]
    return {
        "audit_unit_id": "AUDIT-PARENT",
        "document_id": "DOC",
        "audit_policy_version": "local-projection-v3",
        "current_pack": {
            "context_pack_id": "P-1",
            "evidence_ids": ["EV-1", "EV-2"],
            "chunks": [{"chunk_id": "CH-1", "text": "source"}],
            "categories": ["data_table"],
        },
        "adjacent_context": [],
        "field_contract": {"stage3a_schema_version": "v"},
        "dependency_hashes": {"pack_sha256": "pack"},
        "migration_contract": {},
        "python_coverage_reasons": ["ambiguous"],
        "local_candidates": candidates,
        "local_issues": [
            {
                "issue_id": "I-1",
                "candidate_id": "C-1",
                "evidence_ids": ["EV-1"],
            },
            {
                "issue_id": "I-2",
                "candidate_id": "C-2",
                "evidence_ids": ["EV-2"],
            },
        ],
        "dependency_registry": [
            {"candidate_id": "DEP-1"},
        ],
        "tables": [
            {
                "table_id": "T-1",
                "caption": "Table",
                "physical_cells": [{"cell_id": "CELL-1"}],
            }
        ],
    }


def _unit(route_class: str = "cross_pack") -> dict[str, object]:
    payload = _payload()
    return {
        "audit_unit_id": payload["audit_unit_id"],
        "context_pack_id": "P-1",
        "dependency_hash": _canonical_json_hash(payload),
        "estimated_input_tokens": 100,
        "reasons": ["cross_pack_semantics"],
        "route_class": route_class,
        "status": "provider_required",
        "route_contract": {},
    }


def test_planner_and_executor_use_identical_token_gate(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = create_routed_executor(
        settings,
        provider=_NoCallProvider(),
    )
    contract, request = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id="DOC",
        unit=_unit(),
        payload=_payload(),
    )
    decision = executor.router.route(_task_context(document_id="DOC", unit=_unit()))
    executor_count, _ = validate_request_token_limits(
        decision,
        request,
    )
    assert contract["serialized_request_token_count"] == executor_count


def test_provider_ready_over_limit_fails_during_planning() -> None:
    with pytest.raises(
        ExecutionFeasibilityError,
        match="exceeds effective limit",
    ):
        _validate_provider_ready_units(
            [
                {
                    "audit_unit_id": "TOO-LARGE",
                    "request_contract": {
                        "within_effective_limit": False,
                        "within_planning_target": False,
                    },
                }
            ]
        )


def test_context_window_exceeded_is_detectable_before_provider(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = create_routed_executor(
        settings,
        provider=_NoCallProvider(),
    )
    payload = _payload()
    payload["current_pack"]["chunks"][0]["text"] = "x" * 250_000  # type: ignore[index]
    contract, request = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id="DOC",
        unit=_unit(),
        payload=payload,
    )
    decision = executor.router.route(_task_context(document_id="DOC", unit=_unit()))
    assert contract["within_effective_limit"] is False
    with pytest.raises(ContextWindowExceeded):
        validate_request_token_limits(decision, request)


def test_route_change_invalidates_canonical_contract(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    executor = create_routed_executor(
        settings,
        provider=_NoCallProvider(),
    )
    cross, _ = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id="DOC",
        unit=_unit("cross_pack"),
        payload=_payload(),
    )
    clear_unit = _unit("clear")
    clear_unit["reasons"] = []
    clear, _ = build_completeness_execution_request_contract(
        settings=settings,
        executor=executor,
        document_id="DOC",
        unit=clear_unit,
        payload=_payload(),
    )
    assert cross["canonical_request_sha256"] != clear["canonical_request_sha256"]
    assert cross["route_fingerprint_sha256"] != clear["route_fingerprint_sha256"]


def test_parent_split_is_lossless_and_has_unique_target_ownership() -> None:
    parent = _payload()
    before = copy.deepcopy(parent)
    child1, _ = _make_child_payload(
        parent=parent,
        candidate_ids=["C-1"],
        ordinal=1,
    )
    child2, _ = _make_child_payload(
        parent=parent,
        candidate_ids=["C-2"],
        ordinal=2,
    )
    children = [
        ({"audit_unit_id": child1["audit_unit_id"]}, child1, {}),
        ({"audit_unit_id": child2["audit_unit_id"]}, child2, {}),
    ]
    coverage = _coverage_manifest(
        parent_payload=parent,
        children=children,
    )
    candidate_ids = {
        row["candidate_id"] for child in (child1, child2) for row in child["local_candidates"]
    }
    assert candidate_ids == {"C-1", "C-2"}
    assert child1["current_pack"] == parent["current_pack"]
    assert child2["current_pack"] == parent["current_pack"]
    assert coverage["owned_target_count"] == len(_targets_for_parent(parent))
    assert coverage["missing_targets"] == []
    assert coverage["duplicate_non_shared_targets"] == []
    assert parent == before


def test_single_child_failure_prevents_parent_completion() -> None:
    parent = _payload()
    child1, _ = _make_child_payload(
        parent=parent,
        candidate_ids=["C-1"],
        ordinal=1,
    )
    child2, _ = _make_child_payload(
        parent=parent,
        candidate_ids=["C-2"],
        ordinal=2,
    )
    with pytest.raises(
        ExecutionFeasibilityError,
        match="incomplete child results",
    ):
        reduce_child_results(
            parent_audit_unit_id="AUDIT-PARENT",
            child_ids=[
                child1["audit_unit_id"],
                child2["audit_unit_id"],
            ],
            child_payloads={
                child1["audit_unit_id"]: child1,
                child2["audit_unit_id"]: child2,
            },
            child_responses={
                child1["audit_unit_id"]: (CompletenessAuditResponse().model_dump(mode="json"))
            },
        )
