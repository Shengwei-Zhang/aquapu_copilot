"""Empty-completion classification, cache gates, and section-map recovery tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    BlockType,
    PageTextSource,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    SourceBlock,
)
from backend.llm.base import ProviderCallMetrics
from backend.llm.empty_completion import (
    EmptyCompletionClass,
    EmptyCompletionError,
    EmptyCompletionMeta,
    classify_empty_completion,
)
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import TaskContext
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.run_lock import RunAlreadyActiveError, RunLock
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    _normalize_section_evidence,
    _validate_partial_section_map,
)
from backend.services.literature.stage2_section_map_recovery import (
    ProviderBlockedError,
    SectionMapRecoveryExhausted,
    deterministic_ambiguous_section_map,
    merge_section_maps,
    recovery_metadata_for_class,
    run_section_map_batch_with_recovery,
    split_block_batch,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _block(block_id: str, *, order: int = 0, text: str = "body") -> SourceBlock:
    return SourceBlock(
        block_id=block_id,
        document_id="DOC",
        page_index=0,
        block_type=BlockType.PARAGRAPH,
        reading_order=order,
        raw_text=text,
        cleaned_text=text,
        source_text_kind=PageTextSource.NATIVE,
        source_checksum="abc",
    )


def _section(block_ids: list[str], role: SectionRole = SectionRole.MATERIALS) -> SectionMapEntry:
    return SectionMapEntry(
        section_id="SEC-" + "-".join(block_ids),
        role=role,
        source_block_ids=block_ids,
        evidence_ids=[f"EV-{bid}" for bid in block_ids],
        confidence=0.9,
        reason="test",
    )


def test_classify_empty_stop_and_length_and_filter() -> None:
    assert (
        classify_empty_completion(
            finish_reason="stop",
            content_length=0,
            reasoning_content_length=1200,
            http_status=200,
        )
        == EmptyCompletionClass.PROVIDER_EMPTY_STOP
    )
    assert (
        classify_empty_completion(
            finish_reason="length",
            content_length=0,
            reasoning_content_length=8000,
            http_status=200,
        )
        == EmptyCompletionClass.OUTPUT_EXHAUSTED
    )
    assert (
        classify_empty_completion(
            finish_reason="content_filter",
            content_length=0,
            reasoning_content_length=0,
            http_status=200,
        )
        == EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER
    )
    assert (
        classify_empty_completion(
            finish_reason=None,
            content_length=0,
            reasoning_content_length=0,
            http_status=None,
            transport_error="ReadTimeout",
        )
        == EmptyCompletionClass.TRANSPORT_OR_TIMEOUT
    )


def test_reasoning_nonempty_content_empty_is_rejected_not_parsed() -> None:
    meta = EmptyCompletionMeta(
        empty_completion_class=EmptyCompletionClass.PROVIDER_EMPTY_STOP,
        content_length=0,
        reasoning_content_length=999,
        finish_reason="stop",
    )
    err = EmptyCompletionError("empty", meta=meta)
    assert err.meta.reasoning_content_length == 999
    assert err.meta.content_length == 0
    # Recovery metadata must never treat reasoning as JSON source.
    assert "reasoning" not in recovery_metadata_for_class(
        EmptyCompletionClass.PROVIDER_EMPTY_STOP,
        base_max_output=4096,
        model_context_window=65536,
    )


def test_empty_completion_not_written_to_success_cache(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
    )

    class _EmptyProvider:
        last_call_metrics: ProviderCallMetrics | None = None

        def generate_routed(
            self,
            payload: dict[str, Any],
            response_model: type[Any],
            *,
            timeout_seconds: float,
            max_retries: int,
        ) -> str:
            del payload, response_model, timeout_seconds, max_retries
            self.last_call_metrics = ProviderCallMetrics(
                model="deepseek-v4-pro",
                latency_seconds=0.1,
                retry_count=0,
                repair_count=0,
                input_character_count=10,
                output_character_count=0,
                success=False,
                finish_reason="stop",
                content_length=0,
                reasoning_content_length=500,
                http_status=200,
                empty_completion_class="provider_empty_stop",
            )
            raise EmptyCompletionError(
                "empty",
                meta=EmptyCompletionMeta(
                    empty_completion_class=EmptyCompletionClass.PROVIDER_EMPTY_STOP,
                    finish_reason="stop",
                    content_length=0,
                    reasoning_content_length=500,
                    http_status=200,
                ),
            )

    executor = RoutedExecutor(
        provider=_EmptyProvider(),
        policy=load_routing_policy(settings),
        settings=settings,
    )
    with pytest.raises(EmptyCompletionError):
        executor.execute(
            context=TaskContext(
                task_type=TaskType.LITERATURE_SECTION_MAP,
                document_id="DOC",
                input_token_estimate=20,
            ),
            messages=[{"role": "user", "content": "blocks"}],
            response_model=SectionMapResponse,
            prompt_version="literature-section-map-v1.1",
            schema_version="literature-stage2-v1.1",
        )
    cache_files = list((tmp_path / "cache").glob("*.json")) if (tmp_path / "cache").exists() else []
    assert cache_files == []
    failures = list((tmp_path / "provider_failures").glob("*.json"))
    assert len(failures) == 1
    payload = json.loads(failures[0].read_text(encoding="utf-8"))
    assert payload["empty_completion"]["reasoning_content_length"] == 500
    assert "reasoning_content" not in payload["empty_completion"]


def test_provider_empty_stop_bounded_retry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery._EMPTY_RETRY_BACKOFF_SECONDS",
        0,
    )
    blocks = [_block("BLK-1", order=0), _block("BLK-2", order=1)]
    calls: list[str] = []

    def execute(*, context: TaskContext, user_payload: dict[str, Any]):
        branch = (context.metadata or {}).get("recovery_branch", "normal")
        calls.append(branch)
        if branch == "normal":
            raise EmptyCompletionError(
                "empty",
                meta=EmptyCompletionMeta(
                    empty_completion_class=EmptyCompletionClass.PROVIDER_EMPTY_STOP,
                    finish_reason="stop",
                    content_length=0,
                    reasoning_content_length=10,
                    http_status=200,
                ),
            )
        result = MagicMock()
        result.cache_hit = False
        result.parsed_result = SectionMapResponse(
            document_id="DOC",
            sections=[_section(["BLK-1", "BLK-2"])],
        )
        return result

    out = run_section_map_batch_with_recovery(
        document_id="DOC",
        blocks=blocks,
        artifact=MagicMock(),
        execute=execute,
        parse=lambda result: result.parsed_result,
        validate_partial=lambda *_args: set(),
        build_context=lambda batch, metadata: TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id="DOC",
            input_token_estimate=10,
            metadata=dict(metadata),
        ),
        build_payload=lambda batch, metadata: {"blocks": [b.block_id for b in batch]},
    )
    assert calls == ["normal", "empty_response_retry"]
    assert len(out.sections) == 1


def test_output_exhausted_triggers_output_or_split_recovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery._EMPTY_RETRY_BACKOFF_SECONDS",
        0,
    )
    blocks = [_block(f"BLK-{i}", order=i) for i in range(4)]
    calls: list[str] = []

    def execute(*, context: TaskContext, user_payload: dict[str, Any]):
        branch = (context.metadata or {}).get("recovery_branch", "normal")
        calls.append(branch)
        if branch in {"normal", "output_reserve_or_medium_thinking"}:
            raise EmptyCompletionError(
                "empty",
                meta=EmptyCompletionMeta(
                    empty_completion_class=EmptyCompletionClass.OUTPUT_EXHAUSTED,
                    finish_reason="length",
                    content_length=0,
                    reasoning_content_length=9000,
                    http_status=200,
                ),
            )
        batch_ids = list(user_payload["required_block_ids"])
        result = MagicMock()
        result.cache_hit = False
        result.parsed_result = SectionMapResponse(
            document_id="DOC",
            sections=[_section(batch_ids)],
        )
        return result

    out = run_section_map_batch_with_recovery(
        document_id="DOC",
        blocks=blocks,
        artifact=MagicMock(),
        execute=execute,
        parse=lambda result: result.parsed_result,
        validate_partial=lambda *_args: set(),
        build_context=lambda batch, metadata: TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id="DOC",
            input_token_estimate=10,
            metadata=dict(metadata),
        ),
        build_payload=lambda batch, metadata: {
            "blocks": [b.block_id for b in batch],
            "required_block_ids": [b.block_id for b in batch],
        },
    )
    assert "output_reserve_or_medium_thinking" in calls
    assert calls.count("split_repair") == 2
    covered = {bid for sec in out.sections for bid in sec.source_block_ids}
    assert covered == {b.block_id for b in blocks}


def test_content_filter_stops_without_infinite_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery._EMPTY_RETRY_BACKOFF_SECONDS",
        0,
    )
    blocks = [_block("BLK-1"), _block("BLK-2")]
    calls = {"n": 0}

    def execute(*, context: TaskContext, user_payload: dict[str, Any]):
        del context, user_payload
        calls["n"] += 1
        raise EmptyCompletionError(
            "blocked",
            meta=EmptyCompletionMeta(
                empty_completion_class=EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER,
                finish_reason="content_filter",
                content_length=0,
                http_status=200,
            ),
        )

    with pytest.raises(ProviderBlockedError):
        run_section_map_batch_with_recovery(
            document_id="DOC",
            blocks=blocks,
            artifact=MagicMock(),
            execute=execute,
            parse=lambda result: result.parsed_result,
            validate_partial=lambda *_args: set(),
            build_context=lambda batch, metadata: TaskContext(
                task_type=TaskType.LITERATURE_SECTION_MAP,
                metadata=dict(metadata),
            ),
            build_payload=lambda batch, metadata: {},
        )
    assert calls["n"] == 1


def test_recovery_exhausted_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery._EMPTY_RETRY_BACKOFF_SECONDS",
        0,
    )
    blocks = [_block("BLK-1"), _block("BLK-2")]

    def execute(*, context: TaskContext, user_payload: dict[str, Any]):
        del context, user_payload
        raise EmptyCompletionError(
            "empty",
            meta=EmptyCompletionMeta(
                empty_completion_class=EmptyCompletionClass.PROVIDER_EMPTY_STOP,
                finish_reason="stop",
                content_length=0,
                http_status=200,
            ),
        )

    with pytest.raises(SectionMapRecoveryExhausted):
        run_section_map_batch_with_recovery(
            document_id="DOC",
            blocks=blocks,
            artifact=MagicMock(),
            execute=execute,
            parse=lambda result: result.parsed_result,
            validate_partial=lambda *_args: set(),
            build_context=lambda batch, metadata: TaskContext(
                task_type=TaskType.LITERATURE_SECTION_MAP,
                metadata=dict(metadata),
            ),
            build_payload=lambda batch, metadata: {},
        )


def test_split_merge_complete_and_overlap_dedupe() -> None:
    blocks = [_block(f"BLK-{i}", order=i) for i in range(4)]
    left, right = split_block_batch(blocks)
    assert left and right
    assert len(left) + len(right) == len(blocks)
    left_map = SectionMapResponse(
        document_id="DOC",
        sections=[_section([b.block_id for b in left])],
    )
    right_map = SectionMapResponse(
        document_id="DOC",
        sections=[_section([b.block_id for b in right])],
    )
    merged = merge_section_maps("DOC", [left_map, right_map], blocks)
    covered = {bid for sec in merged.sections for bid in sec.source_block_ids}
    assert covered == {b.block_id for b in blocks}

    dup_a = SectionMapResponse(document_id="DOC", sections=[_section(["BLK-0"])])
    dup_b = SectionMapResponse(
        document_id="DOC",
        sections=[_section(["BLK-0"]), _section(["BLK-1"])],
    )
    merged_dup = merge_section_maps(
        "DOC",
        [dup_a, dup_b],
        [_block("BLK-0"), _block("BLK-1")],
    )
    assert sum(1 for sec in merged_dup.sections if sec.source_block_ids == ["BLK-0"]) == 1


def test_merge_rejects_unknown_and_conflicting_duplicate_payload() -> None:
    blocks = [_block("BLK-1"), _block("BLK-2")]
    good = SectionMapResponse(
        document_id="DOC",
        sections=[_section(["BLK-1"]), _section(["BLK-2"])],
    )
    unknown = SectionMapResponse(
        document_id="DOC",
        sections=[_section(["BLK-1"]), _section(["BLK-999"])],
    )
    with pytest.raises(ValueError, match="unknown block_id"):
        merge_section_maps("DOC", [unknown], blocks)

    conflict_a = SectionMapResponse(
        document_id="DOC",
        sections=[_section(["BLK-1"], role=SectionRole.MATERIALS)],
    )
    conflict_b = SectionMapResponse(
        document_id="DOC",
        sections=[_section(["BLK-1"], role=SectionRole.ABSTRACT), _section(["BLK-2"])],
    )
    with pytest.raises(ValueError, match="different payload"):
        merge_section_maps("DOC", [conflict_a, conflict_b], blocks)
    assert good.document_id == "DOC"


def test_interrupted_checkpoint_not_success_resume(tmp_path: Path) -> None:
    service = Stage2PipelineService(
        Settings(
            _env_file=None,
            project_root=tmp_path,
            literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
            deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
            literature_v2_stage2_root=tmp_path / "stage2",
        )
    )
    path = tmp_path / "stage2_checkpoint.json"
    service._write_interrupted_checkpoint(path, "fp-test")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["completed_stage"] == "interrupted"
    assert service._checkpoint_outputs_valid(payload, tmp_path) is False


def test_run_lock_active_and_stale(tmp_path: Path) -> None:
    lock_path = tmp_path / "run.lock"
    with (
        RunLock(lock_path, "run-a"),
        pytest.raises(RunAlreadyActiveError),
        RunLock(lock_path, "run-b"),
    ):
        pass
    # Stale lock with dead pid is recoverable.
    lock_path.write_text(
        json.dumps({"run_id": "old", "pid": 99999999, "created_at": "2000-01-01T00:00:00+00:00"}),
        encoding="utf-8",
    )
    with RunLock(lock_path, "run-c", stale_after_seconds=0):
        assert lock_path.is_file()
    assert not lock_path.exists()


def test_normalize_dedupe_covers_batch_exactly_once(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.services.literature.stage2_chunking import evidence_id_for_source

    monkeypatch.setattr(
        "backend.services.literature.stage2_pipeline._all_evidence_ids",
        lambda _artifact: {
            evidence_id_for_source(bid) for bid in ("BLK-1", "BLK-2", "BLK-3")
        },
    )
    raw = SectionMapResponse(
        document_id="DOC",
        sections=[
            _section(["BLK-1", "BLK-2"], role=SectionRole.MATERIALS),
            _section(["BLK-2", "BLK-3"], role=SectionRole.FORMULATION),
            _section(["BLK-1"], role=SectionRole.ABSTRACT),
        ],
    )
    cleaned = _normalize_section_evidence(raw)
    found = [bid for sec in cleaned.sections for bid in sec.source_block_ids]
    assert found == ["BLK-1", "BLK-2", "BLK-3"]
    assert len(cleaned.sections) == 2
    missing = _validate_partial_section_map(
        cleaned,
        [_block("BLK-1"), _block("BLK-2"), _block("BLK-3")],
        MagicMock(),
    )
    assert missing == set()


def test_structure_failure_depth_cap_uses_deterministic_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery._EMPTY_RETRY_BACKOFF_SECONDS",
        0,
    )
    monkeypatch.setattr(
        "backend.services.literature.stage2_section_map_recovery.MAX_SECTION_MAP_SPLIT_DEPTH",
        0,
    )
    blocks = [_block("BLK-1"), _block("BLK-2")]
    calls = {"n": 0}

    def execute(*, context: TaskContext, user_payload: dict[str, Any]):
        del context, user_payload
        calls["n"] += 1
        result = MagicMock()
        result.cache_hit = False
        result.parsed_result = SectionMapResponse(
            document_id="DOC",
            sections=[_section(["BLK-1"])],  # incomplete → structure failure
        )
        return result

    audit: list[dict[str, Any]] = []
    out = run_section_map_batch_with_recovery(
        document_id="DOC",
        blocks=blocks,
        artifact=MagicMock(),
        execute=execute,
        parse=lambda result: result.parsed_result,
        validate_partial=lambda partial, batch, _artifact: (
            {b.block_id for b in batch}
            - {bid for sec in partial.sections for bid in sec.source_block_ids}
        ),
        build_context=lambda batch, metadata: TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id="DOC",
            metadata=dict(metadata),
        ),
        build_payload=lambda batch, metadata: {"blocks": [b.block_id for b in batch]},
        audit=audit,
        split_depth=0,
    )
    covered = {bid for sec in out.sections for bid in sec.source_block_ids}
    assert covered == {"BLK-1", "BLK-2"}
    assert any(row.get("recovery_branch") == "deterministic_ambiguous_fallback" for row in audit)
    assert calls["n"] == 1


def test_deterministic_ambiguous_section_map_covers_all_blocks() -> None:
    blocks = [_block("BLK-A"), _block("BLK-B")]
    out = deterministic_ambiguous_section_map("DOC", blocks)
    assert {bid for sec in out.sections for bid in sec.source_block_ids} == {
        "BLK-A",
        "BLK-B",
    }
    assert all(sec.role == SectionRole.AMBIGUOUS for sec in out.sections)


def test_default_unit_test_provider_calls_remain_zero_on_settings() -> None:
    settings = Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        aquapu_allow_real_api=False,
    )
    assert settings.aquapu_allow_real_api is False
