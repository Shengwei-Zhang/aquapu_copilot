"""Bounded transport retry policy tests."""

from __future__ import annotations

import httpx
import pytest

from backend.llm.empty_completion import (
    EmptyCompletionClass,
    EmptyCompletionError,
    EmptyCompletionMeta,
)
from backend.services.literature.transport_retry import (
    RequestIdentity,
    TransportRetryPool,
    TransportRetryStopped,
    classify_transport_error,
    execute_with_transport_retry,
    network_transport_preflight,
)


def _identity() -> RequestIdentity:
    return RequestIdentity(
        canonical_request_sha256="request-sha",
        cache_key="cache-key",
        dependency_hash="dependency-sha",
        model_name="deepseek-v4-pro",
        model_tier="pro",
        thinking_mode="disabled",
        reasoning_effort=None,
        configured_max_output_tokens=8192,
    )


class _Usage:
    def __init__(self) -> None:
        self.calls = 0
        self.input_tokens = 0

    def attempt(self) -> None:
        self.calls += 1
        self.input_tokens += 100

    def snapshot(self) -> dict[str, int]:
        return {
            "billable_calls": self.calls,
            "input_tokens": self.input_tokens,
            "output_tokens": 0,
        }


def _connect_error() -> httpx.ConnectError:
    return httpx.ConnectError(
        "[Errno 8] nodename nor servname provided",
        request=httpx.Request("POST", "https://api.deepseek.com/chat/completions"),
    )


def test_dns_connect_error_retries_same_request_and_writes_success_once() -> None:
    usage = _Usage()
    identities: list[RequestIdentity] = []
    rows: list[dict[str, object]] = []
    saved: list[str] = []

    def call() -> str:
        identities.append(_identity())
        usage.attempt()
        if usage.calls == 1:
            raise _connect_error()
        return "valid-json"

    result = execute_with_transport_retry(
        call=call,
        identity=_identity(),
        current_identity=_identity,
        retry_pool=TransportRetryPool(limit=3),
        max_transport_retries=1,
        usage_snapshot=usage.snapshot,
        on_attempt=rows.append,
        sleep=lambda _: None,
    )
    saved.append(result.value)

    assert result.value == "valid-json"
    assert identities == [_identity(), _identity()]
    assert [row["canonical_request_sha256"] for row in rows] == [
        "request-sha",
        "request-sha",
    ]
    assert [row["cache_key"] for row in rows] == ["cache-key", "cache-key"]
    assert saved == ["valid-json"]
    assert usage.calls == 2


def test_output_exhausted_never_retries() -> None:
    usage = _Usage()
    pool = TransportRetryPool(limit=3)
    meta = EmptyCompletionMeta(
        finish_reason="length",
        content_length=0,
        reasoning_content_length=29_181,
        empty_completion_class=EmptyCompletionClass.OUTPUT_EXHAUSTED,
    )

    def call() -> str:
        usage.attempt()
        raise EmptyCompletionError("output exhausted", meta=meta)

    with pytest.raises(TransportRetryStopped) as captured:
        execute_with_transport_retry(
            call=call,
            identity=_identity(),
            current_identity=_identity,
            retry_pool=pool,
            max_transport_retries=1,
            usage_snapshot=usage.snapshot,
            on_attempt=lambda _: None,
            sleep=lambda _: None,
        )

    assert usage.calls == 1
    assert pool.used == 0
    assert not captured.value.attempts[0]["retryable_transport_error"]


def test_global_retry_pool_is_strictly_limited() -> None:
    usage = _Usage()
    pool = TransportRetryPool(limit=1)

    def always_fails() -> str:
        usage.attempt()
        raise _connect_error()

    with pytest.raises(TransportRetryStopped):
        execute_with_transport_retry(
            call=always_fails,
            identity=_identity(),
            current_identity=_identity,
            retry_pool=pool,
            max_transport_retries=2,
            usage_snapshot=usage.snapshot,
            on_attempt=lambda _: None,
            sleep=lambda _: None,
        )

    assert pool.used == 1
    assert usage.calls == 2


def test_changed_request_or_cache_key_stops_before_provider() -> None:
    usage = _Usage()
    changed = RequestIdentity(**{**_identity().__dict__, "cache_key": "changed"})

    with pytest.raises(TransportRetryStopped, match="identity changed"):
        execute_with_transport_retry(
            call=lambda: usage.attempt(),
            identity=_identity(),
            current_identity=lambda: changed,
            retry_pool=TransportRetryPool(limit=3),
            max_transport_retries=1,
            usage_snapshot=usage.snapshot,
            on_attempt=lambda _: None,
            sleep=lambda _: None,
        )

    assert usage.calls == 0


def test_non_transient_http_status_does_not_retry() -> None:
    request = httpx.Request("POST", "https://api.deepseek.com/chat/completions")
    response = httpx.Response(401, request=request)
    retryable, reason = classify_transport_error(
        httpx.HTTPStatusError("unauthorized", request=request, response=response)
    )
    assert not retryable
    assert reason == "HTTP_401"


def test_dns_preflight_failure_has_no_provider_attempt() -> None:
    def resolver(*_: object, **__: object) -> object:
        raise OSError("dns unavailable")

    result = network_transport_preflight(
        base_url="https://api.deepseek.com",
        attempts=3,
        resolver=resolver,
    )
    assert result["status"] == "network_preflight_failed"
    assert len(result["attempts"]) == 3
    assert result["provider_attempts"] == 0
    assert not result["api_key_used"]
    assert not result["http_request_sent"]
