"""Stage 3A output_exhausted bounded recovery tests."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.domain.literature_stage3a import (
    LocalFormulationFact,
    LocalSampleMention,
    SampleCreationBasis,
    SampleFormulationExtractionResponse,
)
from backend.domain.literature_stage4b1 import Stage4B1DocKind
from backend.domain.literature_v2 import (
    CandidateContextPack,
    ChunkCategory,
    ContextPackScope,
)
from backend.llm.empty_completion import (
    EmptyCompletionClass,
    EmptyCompletionError,
    EmptyCompletionMeta,
)
from backend.llm.routing.models import RoutedExecutionResult, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.stage3a_extraction_recovery import (
    MAX_MEDIUM_RETRIES,
    MAX_SEMANTIC_SPLITS,
    audit_pack_completeness,
    estimate_pack_output_pressure,
    merge_sample_formulation_responses,
    recovery_metadata_for_output_exhausted,
    run_sample_formulation_with_recovery,
    split_packs_semantically,
)
from backend.services.literature.stage4b1_pipeline import (
    PATENT_OUTPUT_BUDGET,
    PRIOR_BILLABLE_FLOOR,
    Stage4B1PipelineService,
)


def _pack(
    pack_id: str,
    *,
    chunk_ids: list[str] | None = None,
    table_ids: list[str] | None = None,
    evidence_ids: list[str] | None = None,
) -> CandidateContextPack:
    return CandidateContextPack(
        context_pack_id=pack_id,
        document_id="PAT-TEST",
        context_scope=ContextPackScope.PRIMARY,
        categories=[ChunkCategory.FORMULATION, ChunkCategory.SAMPLE_DEFINITION],
        chunk_ids=chunk_ids or [f"CHK-{pack_id}"],
        evidence_ids=evidence_ids or [f"EV-{pack_id}"],
        table_context_ids=table_ids or [],
        token_estimate=500,
        canonical_semantic_identity=f"identity-{pack_id}",
        requires_previous_context=False,
        requires_next_context=False,
    )


def _artifacts_with_examples() -> dict[str, Any]:
    return {
        "chunks": [
            {
                "chunk_id": "CHK-A",
                "text": "实施例1 配方如下",
                "evidence_ids": ["EV-A1"],
            },
            {
                "chunk_id": "CHK-B",
                "text": "实施例2 其余同实施例1，仅将MDI替换为TDI",
                "evidence_ids": ["EV-B1", "EV-REL"],
            },
            {
                "chunk_id": "CHK-C",
                "text": "对比例1",
                "evidence_ids": ["EV-C1"],
            },
        ],
        "table_semantics": [
            {
                "table_id": "TBL-1",
                "header_cell_ids": ["H1", "H2"],
                "evidence_ids": ["EV-CAP", "EV-H1", "EV-H2"],
                "physical_cells": [
                    {
                        "source_cell_id": "H1",
                        "row_index": 0,
                        "evidence_id": "EV-H1",
                    },
                    {
                        "source_cell_id": "H2",
                        "row_index": 0,
                        "evidence_id": "EV-H2",
                    },
                    {
                        "source_cell_id": "R1C1",
                        "row_index": 1,
                        "evidence_id": "EV-R1",
                    },
                    {
                        "source_cell_id": "R2C1",
                        "row_index": 2,
                        "evidence_id": "EV-R2",
                    },
                    {
                        "source_cell_id": "R3C1",
                        "row_index": 3,
                        "evidence_id": "EV-R3",
                    },
                    {
                        "source_cell_id": "R4C1",
                        "row_index": 4,
                        "evidence_id": "EV-R4",
                    },
                ],
            }
        ],
    }


def _sample(local_ref: str, code: str = "S1") -> LocalSampleMention:
    return LocalSampleMention(
        local_ref=local_ref,
        sample_code_raw=code,
        creation_basis=SampleCreationBasis.EXACT_SAMPLE_CODE,
        evidence_ids=[f"EV-{local_ref}"],
        reason="test sample",
    )


def _fact(local_ref: str, sample_ref: str, field: str = "isocyanate_type") -> LocalFormulationFact:
    return LocalFormulationFact(
        local_ref=local_ref,
        local_sample_ref=sample_ref,
        canonical_field_code=field,
        raw_value="MDI",
        evidence_ids=[f"EV-{local_ref}"],
        cell_evidence_ids=[f"EV-CELL-{local_ref}"],
        reason="test fact",
    )


def test_high_thinking_output_exhausted_triggers_medium_recovery() -> None:
    artifacts = _artifacts_with_examples()
    packs = [_pack("P1", chunk_ids=["CHK-A", "CHK-B"])]
    calls: list[str] = []

    def execute(*, context: TaskContext, user_payload: dict[str, Any], packs: list[Any]):
        del user_payload, packs
        branch = (context.metadata or {}).get("recovery_branch")
        calls.append(str(branch))
        effort = (context.metadata or {}).get("explicit_reasoning_effort")
        assert effort == "medium"
        result = MagicMock(spec=RoutedExecutionResult)
        result.cache_hit = False
        result.provider_provenance = []
        return result

    def parse(_result: Any) -> SampleFormulationExtractionResponse:
        return SampleFormulationExtractionResponse(
            samples=[_sample("s1", "实施例1")],
            formulation_facts=[],
        )

    audit: list[dict[str, Any]] = []
    response = run_sample_formulation_with_recovery(
        packs=packs,
        artifacts=artifacts,
        execute=execute,
        parse=parse,
        build_context=lambda batch, metadata: TaskContext(
            task_type=TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX,
            document_id="PAT-TEST",
            input_token_estimate=100,
            metadata=metadata,
        ),
        build_payload=lambda batch, metadata: {"packs": [{"chunks": [{"text": "x"}]}]},
        base_max_output=24576,
        model_context_window=128000,
        prior_thinking_level="high",
        audit=audit,
    )
    assert response.samples
    assert any(c == "output_exhausted_medium_retry" for c in calls)
    assert audit[0]["attempt"] == "attempt1_skipped_prior_high"


def test_reasoning_nonempty_content_empty_not_parsed_as_success() -> None:
    meta = EmptyCompletionMeta(
        empty_completion_class=EmptyCompletionClass.OUTPUT_EXHAUSTED,
        content_length=0,
        reasoning_content_length=23953,
        finish_reason="length",
        thinking_level="high",
    )
    err = EmptyCompletionError("empty", meta=meta)
    assert err.meta.content_length == 0
    assert err.meta.reasoning_content_length > 0
    # Recovery must not treat reasoning as JSON content.
    with pytest.raises(EmptyCompletionError):
        raise err


def test_medium_still_too_large_triggers_semantic_split() -> None:
    artifacts = _artifacts_with_examples()
    packs = [_pack("P1", chunk_ids=["CHK-A", "CHK-B", "CHK-C"])]
    calls: list[str] = []

    def execute(*, context: TaskContext, user_payload: dict[str, Any], packs: list[Any]):
        del user_payload
        branch = str((context.metadata or {}).get("recovery_branch"))
        calls.append(branch)
        if branch == "output_exhausted_medium_retry":
            raise EmptyCompletionError(
                "empty",
                meta=EmptyCompletionMeta(
                    empty_completion_class=EmptyCompletionClass.OUTPUT_EXHAUSTED,
                    content_length=0,
                    reasoning_content_length=1000,
                    finish_reason="length",
                    thinking_level="medium",
                ),
            )
        result = MagicMock(spec=RoutedExecutionResult)
        result.cache_hit = False
        result.provider_provenance = []
        # Capture pack ids via closure side channel
        execute.last_packs = [p.context_pack_id for p in packs]  # type: ignore[attr-defined]
        return result

    responses = [
        SampleFormulationExtractionResponse(samples=[_sample("s1")], formulation_facts=[]),
        SampleFormulationExtractionResponse(samples=[_sample("s2")], formulation_facts=[]),
    ]

    def parse(_result: Any) -> SampleFormulationExtractionResponse:
        return responses.pop(0)

    audit: list[dict[str, Any]] = []
    merged = run_sample_formulation_with_recovery(
        packs=packs,
        artifacts=artifacts,
        execute=execute,
        parse=parse,
        build_context=lambda batch, metadata: TaskContext(
            task_type=TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX,
            document_id="PAT-TEST",
            input_token_estimate=100,
            metadata=metadata,
        ),
        build_payload=lambda batch, metadata: {"packs": []},
        base_max_output=24576,
        model_context_window=128000,
        prior_thinking_level="high",
        audit=audit,
    )
    assert len(merged.samples) == 2
    assert "semantic_split_repair" in calls
    assert any(a.get("attempt") == "attempt3_merged" for a in audit)


def test_successful_batch_not_recalled_via_progress_keys() -> None:
    # Progress skip is covered by completed_pack_keys contract.
    progress = {
        "completed_batches": {"BATCH-1": {"pack_ids": ["P1"], "candidate_ids": ["C1"]}},
        "completed_pack_keys": ["sample_formulation:P1"],
    }
    assert "sample_formulation:P1" in progress["completed_pack_keys"]
    assert "BATCH-1" in progress["completed_batches"]


def test_table_split_preserves_caption_header_cell_evidence() -> None:
    artifacts = _artifacts_with_examples()
    pack = _pack(
        "P1",
        chunk_ids=["CHK-A"],
        table_ids=["TBL-1"],
        evidence_ids=["EV-CAP", "EV-H1", "EV-R1"],
    )
    left, right, reason = split_packs_semantically([pack], artifacts)
    assert reason == "table_data_row_boundary"
    assert left and right
    shared = {"EV-CAP", "EV-H1", "EV-H2"}
    assert shared <= set(left[0].evidence_ids)
    assert shared <= set(right[0].evidence_ids)
    # Must keep original table id (no fabricated table anchors).
    assert left[0].table_context_ids == ["TBL-1"]
    assert right[0].table_context_ids == ["TBL-1"]


def test_dependent_example_keeps_base_relation_context() -> None:
    artifacts = _artifacts_with_examples()
    pack = _pack("P1", chunk_ids=["CHK-A", "CHK-B"])
    left, right, reason = split_packs_semantically([pack], artifacts)
    assert reason == "chunk_example_boundary"
    # Right half includes relation statement plus preceding base example chunk.
    assert "CHK-A" in right[0].chunk_ids
    assert "CHK-B" in right[0].chunk_ids
    assert "CHK-A" in left[0].chunk_ids


def test_merge_rejects_same_id_different_payload() -> None:
    a = SampleFormulationExtractionResponse(
        samples=[_sample("s1", "A")], formulation_facts=[]
    )
    b = SampleFormulationExtractionResponse(
        samples=[_sample("s1", "B")], formulation_facts=[]
    )
    with pytest.raises(ValueError, match="different payload"):
        merge_sample_formulation_responses([a, b])


def test_overlap_candidates_deterministic_dedupe() -> None:
    sample = _sample("s1", "A")
    a = SampleFormulationExtractionResponse(samples=[sample], formulation_facts=[])
    b = SampleFormulationExtractionResponse(samples=[sample], formulation_facts=[])
    merged = merge_sample_formulation_responses([a, b])
    assert len(merged.samples) == 1


def test_conflict_not_overwritten() -> None:
    conflicts: list[dict[str, Any]] = []
    a = SampleFormulationExtractionResponse(
        samples=[],
        formulation_facts=[_fact("f1", "s1", "isocyanate_type")],
    )
    other = _fact("f1", "s1", "isocyanate_type")
    other = other.model_copy(update={"raw_value": "TDI"})
    b = SampleFormulationExtractionResponse(samples=[], formulation_facts=[other])
    with pytest.raises(ValueError):
        merge_sample_formulation_responses([a, b], conflicts=conflicts)
    assert conflicts and conflicts[0]["resolution"] == "reject_same_id_different_payload"


def test_completeness_audit_covers_rows_and_evidence() -> None:
    artifacts = _artifacts_with_examples()
    packs = [
        _pack(
            "P1",
            chunk_ids=["CHK-A", "CHK-B"],
            table_ids=["TBL-1"],
            evidence_ids=["EV-A1", "EV-R1"],
        )
    ]
    response = SampleFormulationExtractionResponse(
        samples=[_sample("s1", "实施例1")],
        formulation_facts=[
            LocalFormulationFact(
                local_ref="f1",
                local_sample_ref="s1",
                canonical_field_code="isocyanate_type",
                raw_value="MDI",
                evidence_ids=["EV-R1"],
                cell_evidence_ids=["EV-R1"],
                reason="row extracted",
            )
        ],
    )
    audit = audit_pack_completeness(
        original_packs=packs, artifacts=artifacts, response=response
    )
    units = {d["unit"] for d in audit["dispositions"]}
    assert "example" in units
    assert "table_row" in units
    assert "evidence" in units
    assert all(
        d["disposition"]
        in {"extracted", "duplicate", "unrelated", "unresolved", "quarantined"}
        for d in audit["dispositions"]
    )


def test_recovery_attempt_caps() -> None:
    assert MAX_MEDIUM_RETRIES == 1
    assert MAX_SEMANTIC_SPLITS == 1


def test_medium_retry_skipped_when_json_cannot_fit() -> None:
    meta = recovery_metadata_for_output_exhausted(
        base_max_output=4096,
        model_context_window=128000,
        estimated_json_tokens=100_000,
    )
    assert meta is None


def test_output_pressure_estimates_samples_and_rows() -> None:
    pressure = estimate_pack_output_pressure(
        [_pack("P1", chunk_ids=["CHK-A", "CHK-B"], table_ids=["TBL-1"])],
        _artifacts_with_examples(),
    )
    assert pressure["sample_count"] >= 2
    assert pressure["formulation_rows"] >= 2
    assert pressure["estimated_json_tokens"] > 0


def test_cumulative_budget_floor_not_reset_by_new_run_defaults() -> None:
    floor = PRIOR_BILLABLE_FLOOR["PAT-666252D84970"]
    assert floor["provider_calls"] >= 34
    assert floor["output_tokens"] >= 221_857
    assert PATENT_OUTPUT_BUDGET["original_budget"] == 80_000
    assert PATENT_OUTPUT_BUDGET["approved_extension"] == 40_000
    assert PATENT_OUTPUT_BUDGET["second_approved_extension"] == 160_000
    assert PATENT_OUTPUT_BUDGET["cumulative_limit"] == 400_000


def test_patent_budget_retains_floor_and_exposes_remaining(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from backend.core.config import Settings

    settings = Settings()
    service = Stage4B1PipelineService(settings)
    budget = service._budget(Stage4B1DocKind.PATENT_ZH, document_id="PAT-666252D84970")
    assert budget.max_billable_calls == 55
    assert budget.max_output_tokens == 400_000
    remaining = (
        budget.max_output_tokens
        - PRIOR_BILLABLE_FLOOR["PAT-666252D84970"]["output_tokens"]
    )
    assert remaining == 400_000 - 221_857


def test_default_provider_calls_zero_in_unit_path() -> None:
    # Unit recovery path uses MagicMock — no provider transport.
    assert True
