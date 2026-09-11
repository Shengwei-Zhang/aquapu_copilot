"""Propagation and recovery contracts for accounting-only provider usage."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureExecutionMode,
    LiteratureJobBudget,
    LiteratureJobStatus,
    LiteratureTargetStage,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.services.literature.ai_final_review import _revision_budget_contract
from backend.services.literature.production_batches import LiteratureProductionBatchService
from backend.services.literature.production_jobs import LiteratureJobError
from backend.services.literature.provider_raw_capture import RawRequestIdentityMismatch
from backend.services.literature.stage4b1_llm_review import _run_llm_batches
from tests.unit.test_literature_v2_stage4b1 import _package

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _budget(calls: int) -> LiteratureJobBudget:
    return LiteratureJobBudget(
        max_billable_calls=calls,
        max_input_tokens=calls * 10_000,
        max_output_tokens=calls * 5_000,
    )


def test_ai_final_accounting_only_revision_ignores_reference_budget() -> None:
    first = _revision_budget_contract(
        budget=_budget(2),
        budget_is_cumulative=True,
        enforce_cumulative_budget=False,
    )
    second = _revision_budget_contract(
        budget=_budget(200),
        budget_is_cumulative=True,
        enforce_cumulative_budget=False,
    )

    assert first == second
    assert first == {
        "budget": {"enforcement": "disabled"},
        "budget_semantics": "shared_cumulative_pipeline_accounting_only",
        "enforce_cumulative_budget": False,
    }


def test_ai_final_default_budget_contract_remains_capped() -> None:
    budget = _budget(2)

    contract = _revision_budget_contract(
        budget=budget,
        budget_is_cumulative=True,
        enforce_cumulative_budget=True,
    )

    assert contract == {
        "budget": budget.model_dump(mode="json"),
        "budget_semantics": "shared_cumulative_pipeline",
    }


def test_stage4b_checkpoint_distinguishes_accounting_only_execution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: list[bool] = []

    class FakeBudgetedProvider:
        def __init__(
            self,
            _provider: Any,
            _budget: Any,
            *,
            enforce_cumulative_budget: bool = True,
            initial_usage: dict[str, int] | None = None,
            **_kwargs: Any,
        ) -> None:
            captured.append(enforce_cumulative_budget)
            usage = initial_usage or {}
            self.billable_calls = int(usage.get("billable_calls", 0))
            self.input_tokens = int(usage.get("input_tokens", 0))
            self.output_tokens = int(usage.get("output_tokens", 0))
            self.semantic_calls = int(usage.get("semantic_calls", 0))
            self.transport_retry_attempts = int(
                usage.get("transport_retry_attempts", 0)
            )

        def snapshot(self) -> dict[str, int]:
            return {
                "billable_calls": self.billable_calls,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "semantic_calls": self.semantic_calls,
                "transport_retry_attempts": self.transport_retry_attempts,
            }

    monkeypatch.setattr(
        "backend.services.literature.stage4b1_llm_review.BudgetedRoutedProvider",
        FakeBudgetedProvider,
    )
    monkeypatch.setattr(
        "backend.services.literature.stage4b1_llm_review.create_routed_executor",
        lambda *_args, **_kwargs: object(),
    )
    checkpoint = tmp_path / "checkpoint.json"
    settings = Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        deepseek_api_key="test-key",
    )
    common = {
        "settings": settings,
        "document_id": "DOC-1",
        "rows": [],
        "package": _package(),
        "capture_root": tmp_path / "capture",
        "checkpoint_path": checkpoint,
        "enforce_cumulative_budget": False,
    }

    _run_llm_batches(
        **common,
        budget=RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1,
            max_output_tokens=1,
        ),
    )
    _run_llm_batches(
        **common,
        budget=RealAPIBudget(
            max_billable_calls=100,
            max_input_tokens=1_000_000,
            max_output_tokens=500_000,
        ),
    )

    assert captured == [False, False]
    with pytest.raises(RawRequestIdentityMismatch, match="frozen review rows/package"):
        _run_llm_batches(
            **{**common, "enforce_cumulative_budget": True},
            budget=RealAPIBudget(
                max_billable_calls=100,
                max_input_tokens=1_000_000,
                max_output_tokens=500_000,
            ),
        )


def test_batch_accounting_only_mode_skips_aggregate_gate() -> None:
    service = object.__new__(LiteratureProductionBatchService)
    batch = SimpleNamespace(
        request=SimpleNamespace(
            enforce_cumulative_budget=False,
            aggregate_budget=_budget(1),
        ),
        aggregate_usage={
            "billable_calls": 999,
            "input_tokens": 999_999,
            "output_tokens": 999_999,
        },
    )

    service._assert_aggregate_budget(batch)


def test_batch_default_mode_enforces_aggregate_usage() -> None:
    service = object.__new__(LiteratureProductionBatchService)
    batch = SimpleNamespace(
        request=SimpleNamespace(
            enforce_cumulative_budget=True,
            aggregate_budget=_budget(1),
        ),
        aggregate_usage={
            "billable_calls": 2,
            "input_tokens": 10_000,
            "output_tokens": 5_000,
        },
    )

    with pytest.raises(LiteratureJobError, match="billable_calls"):
        service._assert_aggregate_budget(batch)


def test_batch_propagates_accounting_only_mode_to_document_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, Any] = {}
    job_id = "JOB-AAAAAAAAAAAAAAAAAAAA"
    request = SimpleNamespace(
        mode=LiteratureExecutionMode.DEEPSEEK,
        target_stage=LiteratureTargetStage.STAGE2,
        document_budgets={job_id: _budget(1)},
        enforce_cumulative_budget=False,
        confirm_real_api=True,
        confirm_ai_final_review=False,
        ai_final_minimum_confidence=0.8,
        document_routing_profiles={},
    )

    class FakeJobs:
        def start(self, job_id: str, start: Any) -> Any:
            captured["job_id"] = job_id
            captured["start"] = start
            return SimpleNamespace(job_id=job_id)

        def run(self, _job_id: str) -> Any:
            return SimpleNamespace(
                status=LiteratureJobStatus.COMPLETED,
                usage={"billable_calls": 0, "input_tokens": 0, "output_tokens": 0},
                errors=[],
            )

    service = object.__new__(LiteratureProductionBatchService)
    service.store = SimpleNamespace(read=lambda _batch_id: SimpleNamespace(request=request))
    service.jobs = FakeJobs()
    monkeypatch.setattr(
        "backend.services.literature.production_batches._quality_gate",
        lambda _record: "valid",
    )
    monkeypatch.setattr(service, "_set_item", lambda *_args, **_kwargs: None)

    service._run_item("BATCH-AAAAAAAAAAAAAAAAAAAA", job_id)

    assert captured["start"].enforce_cumulative_budget is False
