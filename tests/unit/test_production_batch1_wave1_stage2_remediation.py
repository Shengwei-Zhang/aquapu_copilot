from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.routing.models import TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.production_batch1_wave1_stage2_remediation import (
    NoProviderCallsAllowed,
    ProfileEvidenceRepairRecord,
    _executor,
    _request_contract,
    evidence_reference_disposition,
    merge_adjacent_section_records,
    validate_exact_block_ownership,
    write_once,
)


def test_exact_block_ownership_requires_complete_unique_coverage() -> None:
    result = validate_exact_block_ownership({"B1", "B2", "B3"}, {"U1": ["B1", "B2"], "U2": ["B3"]})
    assert result == {
        "missing": [],
        "extra": [],
        "duplicate_owner": [],
        "owned": 3,
        "valid": True,
    }


@pytest.mark.parametrize(
    "owners",
    [
        {"U1": ["B1"]},
        {"U1": ["B1", "B2"], "U2": ["B2"]},
        {"U1": ["B1", "B2", "B4"]},
    ],
)
def test_exact_block_ownership_rejects_missing_duplicate_or_extra(
    owners: dict[str, list[str]],
) -> None:
    with pytest.raises(RuntimeError, match="invalid block ownership"):
        validate_exact_block_ownership({"B1", "B2"}, owners)


def test_adjacent_sections_merge_only_when_semantically_compatible() -> None:
    records = [
        {
            "first_ordinal": 1,
            "last_ordinal": 1,
            "role": "methods",
            "title": "Method",
            "section_path": ["Method"],
            "block_ids": ["B1"],
            "evidence_ids": ["E1"],
        },
        {
            "first_ordinal": 2,
            "last_ordinal": 2,
            "role": "methods",
            "title": "Method",
            "section_path": ["Method"],
            "block_ids": ["B2"],
            "evidence_ids": ["E2"],
        },
        {
            "first_ordinal": 3,
            "last_ordinal": 3,
            "role": "results",
            "title": "Results",
            "section_path": ["Results"],
            "block_ids": ["B3"],
            "evidence_ids": ["E3"],
        },
    ]
    merged = merge_adjacent_section_records(records)
    assert len(merged) == 2
    assert merged[0]["block_ids"] == ["B1", "B2"]
    assert merged[0]["evidence_ids"] == ["E1", "E2"]


def test_adjacent_sections_do_not_merge_conflicting_heading() -> None:
    records = [
        {
            "first_ordinal": 1,
            "last_ordinal": 1,
            "role": "methods",
            "title": "A",
            "section_path": ["A"],
            "block_ids": ["B1"],
            "evidence_ids": [],
        },
        {
            "first_ordinal": 2,
            "last_ordinal": 2,
            "role": "methods",
            "title": "B",
            "section_path": ["B"],
            "block_ids": ["B2"],
            "evidence_ids": [],
        },
    ]
    assert len(merge_adjacent_section_records(records)) == 2


def test_pack_evidence_closure_never_uses_text_only_locator_match() -> None:
    closure_ids = {"EVD-A"}
    aliases = {"EVD-B": "EVD-A"}
    different_locator = {"EVD-C"}

    def disposition(evidence_id: str) -> str:
        return evidence_reference_disposition(
            evidence_id,
            closure_ids=closure_ids,
            aliases=aliases,
            same_text_different_locator_ids=different_locator,
        )

    assert disposition("EVD-A") == "pack_bound"
    assert disposition("EVD-B") == "canonical_alias"
    assert disposition("EVD-C") == "rejected_same_text_different_locator"
    assert disposition("EVD-D") == "rejected_out_of_pack"


def test_write_once_is_noop_for_same_bytes_and_rejects_change(tmp_path: Path) -> None:
    path = tmp_path / "artifact.json"
    first = write_once(path, b'{"stable":true}\n')
    assert write_once(path, b'{"stable":true}\n') == first
    with pytest.raises(RuntimeError, match="write-once artifact mismatch"):
        write_once(path, b'{"stable":false}\n')


def test_supported_profile_evidence_repair_requires_whitelisted_evidence() -> None:
    with pytest.raises(ValueError, match="requires evidence_ids"):
        ProfileEvidenceRepairRecord(
            assertion_name="title",
            disposition="supported",
            evidence_ids=[],
            reason="unsupported empty evidence selection",
        )


def test_planning_provider_is_hard_disabled() -> None:
    with pytest.raises(RuntimeError, match="provider calls are forbidden"):
        NoProviderCallsAllowed().generate_routed()


def test_output_feasibility_fails_before_provider() -> None:
    class TinyResponse(BaseModel):
        value: str

    settings = Settings()
    executor = _executor(settings)
    context = TaskContext(
        task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
        document_id="DOC-TEST",
        input_token_estimate=100,
        metadata={"r2_model_tier": "pro", "r2_max_output": 1_000},
    )
    with pytest.raises(RuntimeError, match="worst-case JSON exceeds configured output"):
        _request_contract(
            executor,
            context=context,
            messages=[{"role": "user", "content": "test"}],
            response_model=TinyResponse,
            prompt_version="test-v1",
            worst_case_output=1_001,
            provider_ready=True,
        )


def test_r2_router_never_enables_thinking_or_pro_high() -> None:
    settings = Settings()
    executor = _executor(settings)
    context = TaskContext(
        task_type=TaskType.LITERATURE_SECTION_MAP,
        document_id="DOC-TEST",
        input_token_estimate=100,
        metadata={"r2_model_tier": "pro", "r2_max_output": 4_500},
    )
    decision = executor.router.route(context)
    assert decision.thinking_mode.value == "disabled"
    assert decision.model_tier.value == "pro"
    assert decision.reasoning_effort is None
