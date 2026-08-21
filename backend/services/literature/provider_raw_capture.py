"""Capture raw provider final content before any business validation."""

from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.llm.base import NonBillableProviderPreflightError, ProviderCallMetrics, T
from backend.llm.routing.executor import canonical_request_payload_hash
from backend.llm.routing.models import RouteDecision, TaskContext

CAPTURE_POLICY_VERSION = "provider-raw-response-capture-v1"


class RawResponseCaptureError(RuntimeError):
    """Raised when raw final content cannot be safely persisted."""


class RawRequestIdentityMismatch(
    RawResponseCaptureError,
    NonBillableProviderPreflightError,
):
    """The local frozen identity differs before a provider request is sent."""


@dataclass(frozen=True)
class RawCaptureContext:
    document_id: str
    execution_unit_id: str
    attempt_id: str
    canonical_request_sha256: str
    cache_key: str
    provider: str
    model: str
    route: dict[str, Any]
    thinking: dict[str, Any]


def _canonical_bytes(payload: dict[str, Any]) -> bytes:
    return (json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()


def atomic_write_capture(
    path: Path,
    payload: dict[str, Any],
    *,
    replace: Any = os.replace,
) -> None:
    """Write one capture atomically; a failed replace leaves no target or temp."""

    data = _canonical_bytes(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_bytes(data)
        replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


class RawCapturingRoutedProvider:
    """Provider decorator that persists final content before returning it."""

    def __init__(
        self,
        provider: Any,
        *,
        capture_root: Path,
        forbidden_secrets: tuple[str, ...] = (),
        execution_unit_ids: dict[str, str] | None = None,
    ) -> None:
        self._provider = provider
        self._capture_root = capture_root
        self._forbidden_secrets = tuple(value for value in forbidden_secrets if value)
        self._execution_unit_ids = dict(execution_unit_ids or {})
        self._thread_state = threading.local()
        self._context: RawCaptureContext | None = None
        self.last_capture: dict[str, Any] | None = None
        self.last_call_metrics: ProviderCallMetrics | None = None

    @property
    def _context(self) -> RawCaptureContext | None:
        return getattr(self._thread_state, "context", None)

    @_context.setter
    def _context(self, value: RawCaptureContext | None) -> None:
        self._thread_state.context = value

    @property
    def last_capture(self) -> dict[str, Any] | None:
        return getattr(self._thread_state, "last_capture", None)

    @last_capture.setter
    def last_capture(self, value: dict[str, Any] | None) -> None:
        self._thread_state.last_capture = value

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        return getattr(self._thread_state, "last_call_metrics", None)

    @last_call_metrics.setter
    def last_call_metrics(self, value: ProviderCallMetrics | None) -> None:
        self._thread_state.last_call_metrics = value

    def bind(self, context: RawCaptureContext) -> None:
        self._context = context
        self.last_capture = None

    def bind_execution(
        self,
        *,
        context: TaskContext,
        decision: RouteDecision,
        canonical_request_sha256: str,
        cache_key: str,
    ) -> None:
        """Bind one routed request without changing its canonical bytes."""

        self.bind(
            RawCaptureContext(
                document_id=context.document_id or "unknown",
                execution_unit_id=self._execution_unit_ids.get(
                    canonical_request_sha256,
                    f"{context.task_type.value}-{canonical_request_sha256[:20]}",
                ),
                attempt_id=f"ATT-{uuid.uuid4().hex.upper()}",
                canonical_request_sha256=canonical_request_sha256,
                cache_key=cache_key,
                provider=decision.provider,
                model=str(decision.model_name or "none"),
                route={
                    "task_type": decision.task_type.value,
                    "model_tier": decision.model_tier.value,
                    "routing_policy_version": decision.routing_policy_version,
                },
                thinking={
                    "mode": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                },
            )
        )

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        context = self._context
        if context is None:
            raise RawResponseCaptureError("raw capture context is not bound")
        if canonical_request_payload_hash(payload) != context.canonical_request_sha256:
            raise RawRequestIdentityMismatch("raw capture request identity mismatch")
        try:
            content = self._provider.generate_routed(
                payload,
                response_model,
                timeout_seconds=timeout_seconds,
                max_retries=max_retries,
            )
        finally:
            self.last_call_metrics = cast(
                ProviderCallMetrics | None,
                self._provider.last_call_metrics,
            )
        if not isinstance(content, str) or not content.strip():
            raise RawResponseCaptureError("provider returned no final content to capture")
        if any(secret in content for secret in self._forbidden_secrets):
            raise RawResponseCaptureError("raw response contains a configured secret")
        metrics = self._provider.last_call_metrics
        raw_bytes = content.encode("utf-8")
        artifact = {
            "version": "provider-raw-response-artifact-v1",
            "capture_policy_version": CAPTURE_POLICY_VERSION,
            "document_id": context.document_id,
            "execution_unit_id": context.execution_unit_id,
            "attempt_id": context.attempt_id,
            "canonical_request_sha256": context.canonical_request_sha256,
            "cache_key": context.cache_key,
            "provider": context.provider,
            "model": metrics.model if metrics else context.model,
            "route": context.route,
            "thinking": context.thinking,
            "finish_reason": metrics.finish_reason if metrics else None,
            "raw_final_content": content,
            "raw_content_sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "raw_content_byte_length": len(raw_bytes),
            "raw_content_unicode_length": len(content),
            "provider_usage": {
                "input_tokens": metrics.prompt_tokens if metrics else None,
                "output_tokens": metrics.completion_tokens if metrics else None,
            },
            "provider_request_id": metrics.provider_request_id if metrics else None,
            "reasoning_content_length": (metrics.reasoning_content_length if metrics else None),
            "reasoning_content_sha256": None,
            "reasoning_content_used_as_answer": False,
            "received_timestamp": datetime.now(UTC).isoformat(),
            "api_key_recorded": False,
        }
        path = self._capture_root / context.execution_unit_id / f"{context.attempt_id}.json"
        try:
            atomic_write_capture(path, artifact)
        except Exception as exc:
            raise RawResponseCaptureError(
                f"raw response capture failed: {type(exc).__name__}"
            ) from exc
        capture = {
            "artifact_path": path.as_posix(),
            "artifact_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "raw_content_sha256": artifact["raw_content_sha256"],
            "raw_content_byte_length": artifact["raw_content_byte_length"],
            "raw_content_unicode_length": artifact["raw_content_unicode_length"],
            "capture_policy_version": CAPTURE_POLICY_VERSION,
            "attempt_id": context.attempt_id,
        }
        self.last_capture = capture
        return content


def load_verified_raw_capture(path: Path) -> dict[str, Any]:
    """Reload a capture and revalidate its exact raw-content hash."""

    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RawResponseCaptureError("raw capture must be a JSON object")
    content = payload.get("raw_final_content")
    if not isinstance(content, str):
        raise RawResponseCaptureError("raw capture has no final content")
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    if digest != payload.get("raw_content_sha256"):
        raise RawResponseCaptureError("raw capture content hash mismatch")
    return payload
