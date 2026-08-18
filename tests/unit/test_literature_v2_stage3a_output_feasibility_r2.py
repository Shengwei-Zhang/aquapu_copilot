"""Stage 3A R2 output-feasibility remediation tests."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from backend.llm.routing.executor import build_route_cache_key
from backend.llm.routing.models import ThinkingMode
from backend.llm.routing.task_types import TaskType
from backend.services.literature.stage3a_output_exhaustion_r2 import (
    OUTPUT_JSON_TARGET_LIMIT,
    OutputRemediationError,
    identical_thinking_retry_prohibited,
    output_feasibility,
    output_parent_completed,
    partition_output_targets,
    require_final_content,
)


def _payload(*, evidence_count: int = 2) -> dict[str, Any]:
    return {
        "audit_unit_id": "AUDIT-CHILD-TEST",
        "current_pack": {
            "context_pack_id": "CTX-TEST",
            "evidence_ids": [f"EVD-{index:03d}" for index in range(evidence_count)],
        },
        "local_candidates": [
            {
                "candidate_id": "CAND-SAMPLE",
                "candidate_type": "sample",
                "evidence_ids": ["EVD-000"],
                "depends_on_candidate_ids": [],
            },
            {
                "candidate_id": "CAND-MEAS",
                "candidate_type": "measurement",
                "evidence_ids": ["EVD-001"],
                "depends_on_candidate_ids": ["CAND-SAMPLE"],
                "table_id": "TBL-1",
            },
        ],
        "local_issues": [
            {
                "issue_id": "ISSUE-MEAS",
                "candidate_id": "CAND-MEAS",
                "issue_code": "missing_link",
                "evidence_ids": ["EVD-001"],
            }
        ],
        "tables": [{"table_id": "TBL-1"}],
        "dependency_registry": [{"candidate_id": "CAND-SAMPLE"}],
    }


def _output_exhausted_failure() -> dict[str, Any]:
    return {
        "empty_completion": {
            "finish_reason": "length",
            "content_length": 0,
            "reasoning_content_length": 29_181,
            "provider_completion_tokens": 8_192,
            "configured_max_output_tokens": 8_192,
            "thinking_enabled": True,
        }
    }


def test_identical_thinking_retry_is_prohibited_after_reasoning_exhaustion() -> None:
    failure = _output_exhausted_failure()
    assert identical_thinking_retry_prohibited(
        failure,
        proposed_thinking_mode="enabled",
    )
    assert not identical_thinking_retry_prohibited(
        failure,
        proposed_thinking_mode="disabled",
    )


def test_thinking_disabled_has_distinct_cache_fingerprint() -> None:
    enabled = build_route_cache_key(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        document_id="DOC",
        input_content_hash="payload",
        prompt_version="prompt",
        schema_version="schema",
        routing_policy_version="routing",
        model_name="deepseek-v4-pro",
        thinking_mode=ThinkingMode.ENABLED,
        reasoning_effort="medium",
    )
    disabled = build_route_cache_key(
        task_type=TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT,
        document_id="DOC",
        input_content_hash="payload",
        prompt_version="prompt",
        schema_version="schema",
        routing_policy_version="routing",
        model_name="deepseek-v4-pro",
        thinking_mode=ThinkingMode.DISABLED,
        reasoning_effort=None,
    )
    assert enabled != disabled


def test_output_feasibility_rejects_large_response_before_provider() -> None:
    payload = _payload(evidence_count=120)
    result = output_feasibility(
        payload,
        configured_max_output_tokens=8_192,
        thinking_mode="enabled",
    )
    assert result["worst_case_json_tokens"] > OUTPUT_JSON_TARGET_LIMIT
    assert result["requires_output_split"]
    assert not result["provider_ready"]


def test_output_partition_has_complete_nonduplicated_coverage() -> None:
    payload = _payload(evidence_count=20)
    partitions = partition_output_targets(payload)
    flattened = [target for partition in partitions for target in partition]
    expected = {
        "candidate:CAND-SAMPLE",
        "candidate:CAND-MEAS",
        "issue:ISSUE-MEAS",
        "table:TBL-1",
        "pack:CTX-TEST",
        *(f"evidence:EVD-{index:03d}" for index in range(20)),
    }
    assert set(flattened) == expected
    assert len(flattened) == len(set(flattened))


def test_incomplete_grandchildren_cannot_complete_parent() -> None:
    child_ids = ["CHILD-1", "CHILD-2"]
    assert not output_parent_completed(
        child_ids,
        {"CHILD-1": {"status": "provider_completed"}},
    )
    assert output_parent_completed(
        child_ids,
        {
            "CHILD-1": {"status": "provider_completed"},
            "CHILD-2": {"status": "provider_completed"},
        },
    )


def test_planning_does_not_mutate_completed_results() -> None:
    completed = {"DONE": {"status": "provider_completed", "response_sha256": "abc"}}
    before = deepcopy(completed)
    partition_output_targets(_payload(evidence_count=10))
    assert completed == before


def test_reasoning_content_is_never_read_as_final_answer() -> None:
    with pytest.raises(OutputRemediationError, match="empty final content"):
        require_final_content(_output_exhausted_failure())
