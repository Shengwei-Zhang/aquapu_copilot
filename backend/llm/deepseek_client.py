"""DeepSeek OpenAI-compatible generation client."""

import json
import time
from typing import Any

import httpx

from backend.core.config import Settings
from backend.core.exceptions import ProviderConfigurationError, ProviderRequestError
from backend.llm.base import EmbeddingClient, ProviderCallMetrics, T

_LEGACY_MODEL_NAMES = {"deepseek-chat", "deepseek-reasoner"}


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
        for attempt in range(retry_limit + 1):
            try:
                request_timeout: float | httpx.Timeout | None = timeout_seconds
                if timeout_seconds is not None:
                    request_timeout = httpx.Timeout(
                        timeout_seconds,
                        connect=self._connect_timeout_seconds,
                    )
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
                    content = data["choices"][0]["message"]["content"]
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError("empty completion")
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
                    )
                    return content.strip()
                response.raise_for_status()
            except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
                last_error = exc
                if isinstance(exc, httpx.ReadTimeout) and attempt >= 1:
                    break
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
            "DeepSeek request failed. Check service availability and configuration."
        ) from last_error


def _strip_markdown_fence(value: str) -> str:
    stripped = value.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1])
    return stripped


def _optional_int(value: Any) -> int | None:
    return int(value) if isinstance(value, int | float) else None
