"""DeepSeek OpenAI-compatible generation client."""

import json
import signal
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import httpx

from backend.core.config import Settings
from backend.core.exceptions import ProviderConfigurationError, ProviderRequestError
from backend.llm.base import EmbeddingClient, ProviderCallMetrics, T
from backend.llm.empty_completion import (
    EmptyCompletionError,
    EmptyCompletionMeta,
    classify_empty_completion,
    response_body_hash,
)

_LEGACY_MODEL_NAMES = {"deepseek-chat", "deepseek-reasoner"}


class _WallClockTimeout(TimeoutError):
    """Hard deadline for proxy/TLS reads that keep resetting HTTP idle timeouts."""


@contextmanager
def _wall_clock_timeout(seconds: float | None) -> Iterator[None]:
    if (
        seconds is None
        or seconds <= 0
        or threading.current_thread() is not threading.main_thread()
        or not hasattr(signal, "setitimer")
    ):
        yield
        return

    previous_handler = signal.getsignal(signal.SIGALRM)
    previous_delay, previous_interval = signal.setitimer(signal.ITIMER_REAL, 0)
    started_at = time.monotonic()

    def _raise_timeout(_signum: int, _frame: Any) -> None:
        raise _WallClockTimeout("DeepSeek request exceeded hard wall-clock deadline")

    signal.signal(signal.SIGALRM, _raise_timeout)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)
        if previous_delay > 0:
            elapsed = time.monotonic() - started_at
            signal.setitimer(
                signal.ITIMER_REAL,
                max(0.001, previous_delay - elapsed),
                previous_interval,
            )


class DeepSeekClient:
    """Generate grounded text with DeepSeek and embed locally."""

    def __init__(
        self,
        settings: Settings,
        embedding_client: EmbeddingClient,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        if not settings.deepseek_api_key:
            raise ProviderConfigurationError(
                "DEEPSEEK_API_KEY is required when LLM_PROVIDER=deepseek."
            )
        model = settings.deepseek_flash_model
        if model in _LEGACY_MODEL_NAMES:
            raise ProviderConfigurationError(
                f"Legacy DeepSeek model name is prohibited: {model}"
            )
        self._api_key = settings.deepseek_api_key
        self._model = model
        self._base_url = settings.deepseek_base_url.rstrip("/")
        self._max_retries = settings.deepseek_max_retries
        self._connect_timeout_seconds = settings.deepseek_connect_timeout_seconds
        self._backoff_seconds = settings.deepseek_backoff_seconds
        self._repair_retries = settings.deepseek_repair_retries
        self._embedding_client = embedding_client
        self._thread_state = threading.local()
        self.last_call_metrics: ProviderCallMetrics | None = None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(
                settings.deepseek_flash_read_timeout_seconds,
                connect=settings.deepseek_connect_timeout_seconds,
            ),
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
        )

    @property
    def last_call_metrics(self) -> ProviderCallMetrics | None:
        """Return metrics for the current request thread.

        Routed literature packs can execute concurrently.  Keeping this value
        thread-local prevents one completed response from being attributed to a
        different in-flight request while retaining the existing provider API.
        """

        return getattr(self._thread_state, "last_call_metrics", None)

    @last_call_metrics.setter
    def last_call_metrics(self, value: ProviderCallMetrics | None) -> None:
        self._thread_state.last_call_metrics = value

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        payload = self._completion_payload(system_prompt, user_prompt)
        return self._request_content(payload)

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        schema = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        structured_prompt = (
            f"{user_prompt}\n\nReturn one JSON object only. It must satisfy this JSON schema:\n"
            f"{schema}"
        )
        payload = self._completion_payload(system_prompt, structured_prompt)
        payload["response_format"] = {"type": "json_object"}
        content = self._request_content(payload)
        repair_count = 0
        while True:
            try:
                result = response_model.model_validate_json(_strip_markdown_fence(content))
                if self.last_call_metrics is not None:
                    self.last_call_metrics = ProviderCallMetrics(
                        **{
                            **self.last_call_metrics.__dict__,
                            "repair_count": repair_count,
                        }
                    )
                return result
            except (ValueError, json.JSONDecodeError) as exc:
                if repair_count >= self._repair_retries:
                    raise ProviderRequestError(
                        "DeepSeek returned JSON that failed schema validation after repair."
                    ) from exc
                repair_count += 1
                repair_payload = self._completion_payload(
                    (
                        "Repair the supplied JSON to match the schema. Do not add factual "
                        "content, evidence, or values. Return one JSON object only."
                    ),
                    (
                        f"Schema:\n{schema}\n\nValidation error:\n{str(exc)[:2000]}"
                        f"\n\nInvalid JSON:\n{content}"
                    ),
                )
                repair_payload["response_format"] = {"type": "json_object"}
                content = self._request_content(repair_payload)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._embedding_client.embed(texts)

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        """Return final content only; reasoning_content is intentionally ignored."""

        del response_model
        model = payload.get("model")
        if not isinstance(model, str) or model in _LEGACY_MODEL_NAMES:
            raise ProviderConfigurationError("A supported routed model is required.")
        return self._request_content(
            payload,
            timeout_seconds=timeout_seconds,
            max_retries=max_retries,
        )

    def _completion_payload(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        return {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
            "stream": False,
        }

    def _request_content(
        self,
        payload: dict[str, Any],
        *,
        timeout_seconds: float | None = None,
        max_retries: int | None = None,
    ) -> str:
        started_at = time.perf_counter()
        input_character_count = sum(
            len(str(message.get("content", "")))
            for message in payload.get("messages", [])
            if isinstance(message, dict)
        )
        last_error: Exception | None = None
        retry_limit = self._max_retries if max_retries is None else max_retries
        hard_deadline = (
            time.monotonic() + timeout_seconds
            if timeout_seconds is not None
            else None
        )
        # Section-map recovery owns bounded retries; transport/empty retries stay local.
        for attempt in range(retry_limit + 1):
            try:
                request_timeout: float | httpx.Timeout | None = timeout_seconds
                remaining_seconds: float | None = None
                if hard_deadline is not None:
                    remaining_seconds = hard_deadline - time.monotonic()
                    if remaining_seconds <= 0:
                        raise _WallClockTimeout(
                            "DeepSeek request exceeded hard wall-clock deadline"
                        )
                    request_timeout = httpx.Timeout(
                        remaining_seconds,
                        connect=self._connect_timeout_seconds,
                    )
                with _wall_clock_timeout(remaining_seconds):
                    response = self._client.post(
                        f"{self._base_url}/chat/completions",
                        json=payload,
                        timeout=request_timeout,
                        headers={
                            "Authorization": f"Bearer {self._api_key}",
                            "Content-Type": "application/json",
                        },
                    )
                if response.status_code not in {408, 429} and response.status_code < 500:
                    response.raise_for_status()
                    data = response.json()
                    choices = data.get("choices")
                    if not isinstance(choices, list) or not choices:
                        meta = self._empty_meta(
                            payload=payload,
                            attempt=attempt,
                            http_status=response.status_code,
                            finish_reason=None,
                            content_length=0,
                            reasoning_len=0,
                            latency=time.perf_counter() - started_at,
                            usage=data.get("usage") if isinstance(data, dict) else None,
                        )
                        self.last_call_metrics = self._metrics_from_empty(
                            payload, attempt, meta, started_at
                        )
                        raise EmptyCompletionError(
                            "malformed provider response: missing choices",
                            meta=meta,
                        )
                    message = choices[0].get("message") or {}
                    # Never use reasoning_content as final JSON.
                    content = message.get("content")
                    reasoning = message.get("reasoning_content")
                    reasoning_len = len(reasoning) if isinstance(reasoning, str) else 0
                    finish = choices[0].get("finish_reason")
                    content_len = len(content.strip()) if isinstance(content, str) else 0
                    if not isinstance(content, str) or not content.strip():
                        meta = self._empty_meta(
                            payload=payload,
                            attempt=attempt,
                            http_status=response.status_code,
                            finish_reason=str(finish) if finish is not None else None,
                            content_length=content_len,
                            reasoning_len=reasoning_len,
                            latency=time.perf_counter() - started_at,
                            usage=data.get("usage") if isinstance(data, dict) else None,
                        )
                        self.last_call_metrics = self._metrics_from_empty(
                            payload, attempt, meta, started_at
                        )
                        raise EmptyCompletionError(
                            "empty completion "
                            f"(class={meta.empty_completion_class.value},"
                            f" finish_reason={meta.finish_reason!r},"
                            f" reasoning_len={reasoning_len})",
                            meta=meta,
                        )
                    content = content.strip()
                    self.last_call_metrics = ProviderCallMetrics(
                        model=str(data.get("model") or payload.get("model") or self._model),
                        latency_seconds=time.perf_counter() - started_at,
                        retry_count=attempt,
                        repair_count=0,
                        input_character_count=input_character_count,
                        output_character_count=len(content),
                        success=True,
                        prompt_tokens=_optional_int(data.get("usage", {}).get("prompt_tokens")),
                        completion_tokens=_optional_int(
                            data.get("usage", {}).get("completion_tokens")
                        ),
                        provider_request_id=str(
                            data.get("id")
                            or response.headers.get("x-request-id")
                            or response.headers.get("request-id")
                            or ""
                        )
                        or None,
                        finish_reason=str(finish) if finish is not None else None,
                        content_length=len(content),
                        reasoning_content_length=reasoning_len,
                        http_status=response.status_code,
                    )
                    return content
                response.raise_for_status()
            except EmptyCompletionError:
                raise
            except (
                httpx.HTTPError,
                KeyError,
                TypeError,
                ValueError,
                _WallClockTimeout,
            ) as exc:
                last_error = exc
                if isinstance(
                    exc,
                    (httpx.ReadTimeout, httpx.ConnectTimeout, _WallClockTimeout),
                ):
                    meta = self._empty_meta(
                        payload=payload,
                        attempt=attempt,
                        http_status=None,
                        finish_reason=None,
                        content_length=0,
                        reasoning_len=0,
                        latency=time.perf_counter() - started_at,
                        usage=None,
                        transport_error=type(exc).__name__,
                    )
                    self.last_call_metrics = self._metrics_from_empty(
                        payload, attempt, meta, started_at
                    )
                    if attempt >= 1:
                        raise EmptyCompletionError(
                            f"transport_or_timeout: {type(exc).__name__}",
                            meta=meta,
                        ) from exc
                if isinstance(exc, httpx.HTTPStatusError):
                    status_code = exc.response.status_code
                    if status_code not in {408, 429} and status_code < 500:
                        break
                if attempt < retry_limit:
                    delay = (2.0, 5.0)[min(attempt, 1)]
                    time.sleep(delay)
        self.last_call_metrics = ProviderCallMetrics(
            model=str(payload.get("model") or self._model),
            latency_seconds=time.perf_counter() - started_at,
            retry_count=retry_limit,
            repair_count=0,
            input_character_count=input_character_count,
            output_character_count=0,
            success=False,
            error_type=type(last_error).__name__ if last_error else "UnknownError",
        )
        raise ProviderRequestError(
            "DeepSeek request failed "
            f"({type(last_error).__name__ if last_error else 'UnknownError'}: "
            f"{last_error}). Check service availability and configuration."
        ) from last_error

    def _empty_meta(
        self,
        *,
        payload: dict[str, Any],
        attempt: int,
        http_status: int | None,
        finish_reason: str | None,
        content_length: int,
        reasoning_len: int,
        latency: float,
        usage: dict[str, Any] | None,
        transport_error: str | None = None,
    ) -> EmptyCompletionMeta:
        thinking_raw = payload.get("thinking")
        thinking: dict[str, Any] = thinking_raw if isinstance(thinking_raw, dict) else {}
        klass = classify_empty_completion(
            finish_reason=finish_reason,
            content_length=content_length,
            reasoning_content_length=reasoning_len,
            http_status=http_status,
            transport_error=transport_error,
        )
        return EmptyCompletionMeta(
            provider="deepseek",
            resolved_model=str(payload.get("model") or self._model),
            thinking_enabled=bool(thinking.get("type") == "enabled"),
            thinking_level=str(payload.get("reasoning_effort") or "") or None,
            configured_max_output_tokens=_optional_int(payload.get("max_tokens")),
            provider_prompt_tokens=_optional_int((usage or {}).get("prompt_tokens")),
            provider_completion_tokens=_optional_int((usage or {}).get("completion_tokens")),
            finish_reason=finish_reason,
            choices_count=None,
            content_length=content_length,
            reasoning_content_length=reasoning_len,
            http_status=http_status,
            attempt_number=attempt,
            cache_hit=False,
            latency_seconds=latency,
            response_hash=response_body_hash(None, reasoning_len, finish_reason),
            empty_completion_class=klass,
        )

    def _metrics_from_empty(
        self,
        payload: dict[str, Any],
        attempt: int,
        meta: EmptyCompletionMeta,
        started_at: float,
    ) -> ProviderCallMetrics:
        return ProviderCallMetrics(
            model=str(payload.get("model") or self._model),
            latency_seconds=time.perf_counter() - started_at,
            retry_count=attempt,
            repair_count=0,
            input_character_count=0,
            output_character_count=0,
            success=False,
            error_type="EmptyCompletionError",
            prompt_tokens=meta.provider_prompt_tokens,
            completion_tokens=meta.provider_completion_tokens,
            finish_reason=meta.finish_reason,
            content_length=meta.content_length,
            reasoning_content_length=meta.reasoning_content_length,
            http_status=meta.http_status,
            empty_completion_class=meta.empty_completion_class.value,
        )


def _strip_markdown_fence(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1])
    return stripped


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None
