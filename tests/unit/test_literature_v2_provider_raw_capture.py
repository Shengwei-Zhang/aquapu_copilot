"""Provider raw-final-content capture tests."""

from __future__ import annotations

import hashlib
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.base import ProviderCallMetrics
from backend.llm.budget import BudgetedRoutedProvider, ProviderBudgetExceeded
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.services.literature.provider_raw_capture import (
    CAPTURE_POLICY_VERSION,
    RawCaptureContext,
    RawCapturingRoutedProvider,
    RawResponseCaptureError,
    atomic_write_capture,
    load_verified_raw_capture,
)


class _Response(BaseModel):
    value: str


class _Provider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.last_call_metrics: ProviderCallMetrics | None = None

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del response_model, timeout_seconds, max_retries
        self.last_call_metrics = ProviderCallMetrics(
            model=str(payload["model"]),
            latency_seconds=0.1,
            retry_count=0,
            repair_count=0,
            input_character_count=100,
            output_character_count=len(self.content),
            success=True,
            prompt_tokens=50,
            completion_tokens=20,
            provider_request_id="provider-request",
            finish_reason="stop",
            reasoning_content_length=7,
        )
        return self.content


class _ConcurrentProvider:
    def __init__(self) -> None:
        self._state = threading.local()
        self.barrier = threading.Barrier(2)

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        return getattr(self._state, "metrics", None)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[BaseModel],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del payload, response_model, timeout_seconds, max_retries
        self.barrier.wait(timeout=2)
        self._state.metrics = ProviderCallMetrics(
            model="deepseek-v4-pro",
            latency_seconds=0.1,
            retry_count=0,
            repair_count=0,
            input_character_count=40,
            output_character_count=16,
            success=True,
            prompt_tokens=10,
            completion_tokens=4,
            provider_request_id=f"request-{threading.get_ident()}",
            finish_reason="stop",
            reasoning_content_length=0,
        )
        return '{"value":"ok"}'


def _context() -> RawCaptureContext:
    return RawCaptureContext(
        document_id="DOC",
        execution_unit_id="UNIT",
        attempt_id="UNIT-attempt-1",
        canonical_request_sha256=canonical_request_payload_hash(
            {"model": "deepseek-v4-pro"}
        ),
        cache_key="cache-key",
        provider="deepseek",
        model="deepseek-v4-pro",
        route={"model_tier": "pro"},
        thinking={"mode": "disabled", "reasoning_effort": None},
    )


def _capture(tmp_path: Path, content: str) -> RawCapturingRoutedProvider:
    provider = RawCapturingRoutedProvider(
        _Provider(content),
        capture_root=tmp_path / "raw_provider_responses",
        forbidden_secrets=("SECRET-API-KEY",),
    )
    provider.bind(_context())
    return provider


def test_raw_content_is_persisted_before_schema_validation(tmp_path: Path) -> None:
    provider = _capture(tmp_path, '{"unexpected":true}')
    content = provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    with pytest.raises(ValueError):
        _Response.model_validate_json(content)

    capture = provider.last_capture
    assert capture is not None
    assert Path(capture["artifact_path"]).is_file()


def test_budget_reservations_allow_bounded_parallel_provider_calls() -> None:
    provider = BudgetedRoutedProvider(
        _ConcurrentProvider(),
        RealAPIBudget(
            max_billable_calls=2,
            max_input_tokens=100,
            max_output_tokens=20,
        ),
    )
    payload = {"model": "deepseek-v4-pro", "max_tokens": 10, "messages": []}

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(
            pool.map(
                lambda _: provider.generate_routed(
                    payload,
                    _Response,
                    timeout_seconds=1,
                    max_retries=0,
                ),
                range(2),
            )
        )

    assert outputs == ['{"value":"ok"}', '{"value":"ok"}']
    assert provider.snapshot()["billable_calls"] == 2
    with pytest.raises(ProviderBudgetExceeded, match="max_billable_calls"):
        provider.generate_routed(
            payload,
            _Response,
            timeout_seconds=1,
            max_retries=0,
        )


def test_note_validation_failure_keeps_raw_response(tmp_path: Path) -> None:
    raw = json.dumps({"value": "N" * 100})
    provider = _capture(tmp_path, raw)
    content = provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    parsed = _Response.model_validate_json(content)
    with pytest.raises(ValueError, match="note"):
        if len(parsed.value) > 64:
            raise ValueError("note bound exceeded")

    artifact = load_verified_raw_capture(
        Path(provider.last_capture["artifact_path"])  # type: ignore[index]
    )
    assert artifact["raw_final_content"] == raw


def test_atomic_replace_interruption_leaves_no_complete_or_temp_file(
    tmp_path: Path,
) -> None:
    target = tmp_path / "capture.json"

    def fail_replace(_: Path, __: Path) -> None:
        raise OSError("interrupted")

    with pytest.raises(OSError, match="interrupted"):
        atomic_write_capture(target, {"raw_final_content": "x"}, replace=fail_replace)
    assert not target.exists()
    assert not target.with_name(".capture.json.tmp").exists()


def test_raw_hash_and_lengths_can_be_recomputed(tmp_path: Path) -> None:
    raw = '{"value":"聚氨酯"}'
    provider = _capture(tmp_path, raw)
    provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    artifact = load_verified_raw_capture(
        Path(provider.last_capture["artifact_path"])  # type: ignore[index]
    )
    assert artifact["raw_content_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    assert artifact["raw_content_byte_length"] == len(raw.encode())
    assert artifact["raw_content_unicode_length"] == len(raw)


def test_api_key_is_never_written(tmp_path: Path) -> None:
    provider = _capture(tmp_path, '{"value":"ok"}')
    provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    artifact_path = Path(provider.last_capture["artifact_path"])  # type: ignore[index]
    text = artifact_path.read_text(encoding="utf-8")
    assert "SECRET-API-KEY" not in text
    assert load_verified_raw_capture(artifact_path)["api_key_recorded"] is False


def test_secret_in_provider_content_fails_capture_closed(tmp_path: Path) -> None:
    provider = _capture(tmp_path, '{"value":"SECRET-API-KEY"}')
    with pytest.raises(RawResponseCaptureError, match="configured secret"):
        provider.generate_routed(
            {"model": "deepseek-v4-pro"},
            _Response,
            timeout_seconds=1,
            max_retries=0,
        )
    assert provider.last_capture is None


def test_capture_preserves_request_and_cache_identity(tmp_path: Path) -> None:
    provider = _capture(tmp_path, '{"value":"ok"}')
    provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    artifact = load_verified_raw_capture(
        Path(provider.last_capture["artifact_path"])  # type: ignore[index]
    )
    assert artifact["canonical_request_sha256"] == canonical_request_payload_hash(
        {"model": "deepseek-v4-pro"}
    )
    assert artifact["cache_key"] == "cache-key"
    assert artifact["capture_policy_version"] == CAPTURE_POLICY_VERSION
    assert artifact["reasoning_content_used_as_answer"] is False


def test_request_identity_preflight_does_not_consume_budget(tmp_path: Path) -> None:
    raw = _capture(tmp_path, '{"value":"ok"}')
    budgeted = BudgetedRoutedProvider(
        raw,
        RealAPIBudget(
            max_billable_calls=1,
            max_input_tokens=1000,
            max_output_tokens=1000,
        ),
    )
    with pytest.raises(RawResponseCaptureError, match="request identity mismatch"):
        budgeted.generate_routed(
            {"model": "a-different-model"},
            _Response,
            timeout_seconds=1,
            max_retries=0,
        )
    assert budgeted.snapshot()["billable_calls"] == 0
    assert budgeted.snapshot()["semantic_calls"] == 0


def test_legacy_sidecar_cache_identity_is_recorded_without_request_mutation(
    tmp_path: Path,
) -> None:
    context = _context()
    legacy_context = RawCaptureContext(
        **{
            **context.__dict__,
            "cache_key": "sidecar-derived-cache-key",
        }
    )
    provider = RawCapturingRoutedProvider(
        _Provider('{"value":"ok"}'),
        capture_root=tmp_path / "raw_provider_responses",
    )
    provider.bind(legacy_context)
    provider.generate_routed(
        {"model": "deepseek-v4-pro"},
        _Response,
        timeout_seconds=1,
        max_retries=0,
    )
    artifact = load_verified_raw_capture(
        Path(provider.last_capture["artifact_path"])  # type: ignore[index]
    )
    assert artifact["cache_key"] == "sidecar-derived-cache-key"
    assert artifact["canonical_request_sha256"] == canonical_request_payload_hash(
        {"model": "deepseek-v4-pro"}
    )
