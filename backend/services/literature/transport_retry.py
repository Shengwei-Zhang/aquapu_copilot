"""Bounded, identity-preserving transport retry controls."""

from __future__ import annotations

import socket
import ssl
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, TypeVar
from urllib.parse import urlparse

import httpx

from backend.llm.budget import ProviderBudgetExceeded
from backend.llm.empty_completion import EmptyCompletionError

T = TypeVar("T")

RETRYABLE_HTTP_STATUS = {408, 429, 500, 502, 503, 504}


class TransportRetryStopped(RuntimeError):
    """Raised when a provider attempt cannot continue under the retry policy."""

    def __init__(
        self,
        message: str,
        *,
        attempts: list[dict[str, Any]],
        cause: Exception,
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.cause = cause


@dataclass
class TransportRetryPool:
    """Document-wide retry allowance shared by all remaining execution units."""

    limit: int = 3
    used: int = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)

    def consume(self) -> None:
        if self.used >= self.limit:
            raise RuntimeError("transport retry pool exhausted")
        self.used += 1


@dataclass(frozen=True)
class RequestIdentity:
    """Fields that must remain byte-identical for a transport retry."""

    canonical_request_sha256: str
    cache_key: str
    dependency_hash: str
    model_name: str
    model_tier: str
    thinking_mode: str
    reasoning_effort: str | None
    configured_max_output_tokens: int


@dataclass
class TransportExecutionResult:
    """Successful call value plus complete attempt provenance."""

    value: Any
    attempts: list[dict[str, Any]] = field(default_factory=list)


def _exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        current = current.__cause__ or current.__context__
    return chain


def classify_transport_error(exc: Exception) -> tuple[bool, str]:
    """Return whether an exception is an explicitly approved transport failure."""

    if isinstance(exc, (EmptyCompletionError, ProviderBudgetExceeded)):
        return False, type(exc).__name__
    chain = _exception_chain(exc)
    for item in chain:
        if isinstance(item, httpx.HTTPStatusError):
            status = item.response.status_code
            return status in RETRYABLE_HTTP_STATUS, f"HTTP_{status}"
        if isinstance(item, httpx.ConnectTimeout):
            return True, "ConnectTimeout"
        if isinstance(item, httpx.ReadTimeout):
            return True, "ReadTimeout"
        if isinstance(item, httpx.ConnectError):
            text = str(item).lower()
            if "ssl" in text or "tls" in text or "handshake" in text:
                return True, "TLSHandshakeError"
            if (
                "name or service" in text
                or "nodename nor servname" in text
                or "temporary failure in name resolution" in text
            ):
                return True, "DNSResolutionError"
            return True, "ConnectError"
        if isinstance(item, httpx.RemoteProtocolError):
            return True, "RemoteProtocolError"
        if isinstance(item, (ConnectionResetError, ConnectionAbortedError)):
            return True, type(item).__name__
        if isinstance(item, ssl.SSLError):
            return True, "TLSHandshakeError"
        if isinstance(item, socket.gaierror):
            return True, "DNSResolutionError"
    return False, type(exc).__name__


def execute_with_transport_retry(
    *,
    call: Callable[[], T],
    identity: RequestIdentity,
    current_identity: Callable[[], RequestIdentity],
    retry_pool: TransportRetryPool,
    max_transport_retries: int,
    usage_snapshot: Callable[[], dict[str, int]],
    on_attempt: Callable[[dict[str, Any]], None],
    sleep: Callable[[float], None] = time.sleep,
    delays: tuple[float, ...] = (3.0, 15.0),
) -> TransportExecutionResult:
    """Execute one semantic unit with bounded transport-only retries."""

    attempts: list[dict[str, Any]] = []
    retries_used = 0
    while True:
        if current_identity() != identity:
            exc = RuntimeError("request identity changed before provider attempt")
            raise TransportRetryStopped(
                str(exc),
                attempts=attempts,
                cause=exc,
            )
        before = usage_snapshot()
        attempt_number = len(attempts) + 1
        try:
            value = call()
        except Exception as exc:
            after = usage_snapshot()
            retryable, reason = classify_transport_error(exc)
            row = {
                "attempt_number": attempt_number,
                "status": "failed",
                "error_type": type(exc).__name__,
                "transport_error_class": reason,
                "retryable_transport_error": retryable,
                "canonical_request_sha256": identity.canonical_request_sha256,
                "cache_key": identity.cache_key,
                "usage_delta": {
                    key: int(after.get(key, 0)) - int(before.get(key, 0))
                    for key in ("billable_calls", "input_tokens", "output_tokens")
                },
                "retry_scheduled": False,
                "retry_wait_seconds": 0.0,
            }
            can_retry = (
                retryable
                and retries_used < max_transport_retries
                and retry_pool.remaining > 0
            )
            if can_retry:
                retry_pool.consume()
                wait_seconds = delays[min(retries_used, len(delays) - 1)]
                retries_used += 1
                row["retry_scheduled"] = True
                row["retry_wait_seconds"] = wait_seconds
            attempts.append(row)
            on_attempt(row)
            if not can_retry:
                raise TransportRetryStopped(
                    f"transport retry stopped after {attempt_number} attempt(s): {reason}",
                    attempts=attempts,
                    cause=exc,
                ) from exc
            sleep(wait_seconds)
            continue
        after = usage_snapshot()
        row = {
            "attempt_number": attempt_number,
            "status": "succeeded",
            "error_type": None,
            "transport_error_class": None,
            "retryable_transport_error": False,
            "canonical_request_sha256": identity.canonical_request_sha256,
            "cache_key": identity.cache_key,
            "usage_delta": {
                key: int(after.get(key, 0)) - int(before.get(key, 0))
                for key in ("billable_calls", "input_tokens", "output_tokens")
            },
            "retry_scheduled": False,
            "retry_wait_seconds": 0.0,
        }
        attempts.append(row)
        on_attempt(row)
        return TransportExecutionResult(value=value, attempts=attempts)


def network_transport_preflight(
    *,
    base_url: str,
    attempts: int = 3,
    timeout_seconds: float = 5.0,
    resolver: Callable[..., Any] = socket.getaddrinfo,
    connector: Callable[..., socket.socket] = socket.create_connection,
    tls_context_factory: Callable[[], ssl.SSLContext] = ssl.create_default_context,
) -> dict[str, Any]:
    """Check DNS plus TCP/TLS reachability without sending an HTTP request."""

    parsed = urlparse(base_url)
    hostname = parsed.hostname
    if not hostname:
        raise ValueError("DeepSeek base URL has no hostname")
    tls = parsed.scheme.lower() == "https"
    port = parsed.port or (443 if tls else 80)
    rows: list[dict[str, Any]] = []
    for number in range(1, attempts + 1):
        row: dict[str, Any] = {
            "attempt_number": number,
            "hostname": hostname,
            "port": port,
            "dns_ok": False,
            "tcp_ok": False,
            "tls_ok": False,
            "http_request_sent": False,
        }
        try:
            addresses = resolver(hostname, port, type=socket.SOCK_STREAM)
            row["dns_ok"] = bool(addresses)
            row["resolved_address_count"] = len(addresses)
            with connector((hostname, port), timeout=timeout_seconds) as raw_socket:
                row["tcp_ok"] = True
                if tls:
                    context = tls_context_factory()
                    with context.wrap_socket(
                        raw_socket,
                        server_hostname=hostname,
                    ) as tls_socket:
                        row["tls_ok"] = True
                        row["tls_version"] = tls_socket.version()
                else:
                    row["tls_ok"] = True
            row["status"] = "reachable"
            rows.append(row)
            return {
                "status": "valid",
                "hostname": hostname,
                "port": port,
                "attempts": rows,
                "provider_attempts": 0,
                "api_key_used": False,
                "http_request_sent": False,
            }
        except Exception as exc:
            row["status"] = "failed"
            row["error_type"] = type(exc).__name__
            row["error"] = str(exc)[:500]
            rows.append(row)
    return {
        "status": "network_preflight_failed",
        "hostname": hostname,
        "port": port,
        "attempts": rows,
        "provider_attempts": 0,
        "api_key_used": False,
        "http_request_sent": False,
    }
