"""Empty-completion classification and sanitized provider failure metadata."""

from __future__ import annotations

import hashlib
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class EmptyCompletionClass(StrEnum):
    OUTPUT_EXHAUSTED = "output_exhausted"
    PROVIDER_EMPTY_STOP = "provider_empty_stop"
    TRANSPORT_OR_TIMEOUT = "transport_or_timeout"
    REFUSAL_OR_CONTENT_FILTER = "refusal_or_content_filter"
    MALFORMED_PROVIDER_RESPONSE = "malformed_provider_response"
    INTERRUPTED_LOCAL_RUN = "interrupted_local_run"


class EmptyCompletionError(RuntimeError):
    """Raised when final content is empty; reasoning_content is never a substitute."""

    def __init__(self, message: str, *, meta: EmptyCompletionMeta) -> None:
        super().__init__(message)
        self.meta = meta


class EmptyCompletionMeta(BaseModel):
    """Desensitized diagnostics — no API keys, prompts, source text, or reasoning body."""

    request_hash: str | None = None
    provider: str = "deepseek"
    route_scenario: str | None = None
    resolved_model: str | None = None
    model_tier: str | None = None
    thinking_enabled: bool | None = None
    thinking_level: str | None = None
    input_token_estimate: int | None = None
    configured_max_output_tokens: int | None = None
    provider_prompt_tokens: int | None = None
    provider_completion_tokens: int | None = None
    finish_reason: str | None = None
    choices_count: int | None = None
    content_length: int = 0
    reasoning_content_length: int = 0
    http_status: int | None = None
    attempt_number: int = 0
    cache_hit: bool = False
    latency_seconds: float | None = None
    response_hash: str | None = None
    empty_completion_class: EmptyCompletionClass
    recovery_branch: str | None = None


def classify_empty_completion(
    *,
    finish_reason: str | None,
    content_length: int,
    reasoning_content_length: int,
    http_status: int | None,
    transport_error: str | None = None,
    interrupted: bool = False,
) -> EmptyCompletionClass:
    if interrupted:
        return EmptyCompletionClass.INTERRUPTED_LOCAL_RUN
    if transport_error in {"ReadTimeout", "ConnectTimeout", "WriteTimeout", "TimeoutException"}:
        return EmptyCompletionClass.TRANSPORT_OR_TIMEOUT
    if http_status in {401, 403, 451} or (
        finish_reason
        and finish_reason.lower() in {"content_filter", "refusal", "safety"}
    ):
        return EmptyCompletionClass.REFUSAL_OR_CONTENT_FILTER
    if finish_reason == "length":
        return EmptyCompletionClass.OUTPUT_EXHAUSTED
    if finish_reason == "stop" and content_length == 0:
        return EmptyCompletionClass.PROVIDER_EMPTY_STOP
    if http_status == 200 and content_length == 0:
        # finish_reason missing from older logs — still an empty final content case
        if reasoning_content_length > 0:
            return EmptyCompletionClass.PROVIDER_EMPTY_STOP
        return EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE
    if finish_reason is None and http_status is None:
        return EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE
    return EmptyCompletionClass.MALFORMED_PROVIDER_RESPONSE


def response_body_hash(content: str | None, reasoning_len: int, finish_reason: str | None) -> str:
    digest = hashlib.sha256(
        f"{finish_reason or ''}|{len(content or '')}|{reasoning_len}".encode()
    ).hexdigest()
    return digest


def sanitize_failure_record(meta: EmptyCompletionMeta) -> dict[str, Any]:
    return meta.model_dump(mode="json")


class ProviderFailureRecord(BaseModel):
    document_id: str | None = None
    task_type: str | None = None
    empty_completion: EmptyCompletionMeta
    notes: list[str] = Field(default_factory=list)
