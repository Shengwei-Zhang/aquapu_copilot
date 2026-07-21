"""Deterministic offline LLM provider."""

import hashlib
import json
import math
import re
from typing import Any

from pydantic import BaseModel

from backend.llm.base import ProviderCallMetrics, T


class MockLLMClient:
    """Small deterministic provider for local development and tests."""

    embedding_dimensions = 1024

    def __init__(
        self,
        structured_responses: dict[str, BaseModel] | None = None,
    ) -> None:
        self._structured_responses = structured_responses or {}
        self.last_call_metrics: ProviderCallMetrics | None = None

    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        digest = hashlib.sha256(f"{system_prompt}\n{user_prompt}".encode()).hexdigest()[:12]
        return f"Mock response [{digest}]: insufficient evidence for a grounded answer."

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        del system_prompt, user_prompt
        configured = self._structured_responses.get(response_model.__name__)
        if configured is not None:
            return response_model.model_validate(configured.model_dump())
        fields: dict[str, Any] = {}
        for name, field in response_model.model_fields.items():
            if field.default is not None:
                fields[name] = field.default
        return response_model.model_validate(fields)

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Create deterministic lexical hash embeddings for offline retrieval."""

        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.embedding_dimensions
            tokens = re.findall(r"[\w-]+", text.lower())
            features = [
                *tokens,
                *(f"{left}_{right}" for left, right in zip(tokens, tokens[1:], strict=False)),
            ]
            for feature in features:
                digest = hashlib.sha256(feature.encode()).digest()
                index = int.from_bytes(digest[:4], "big") % self.embedding_dimensions
                sign = 1.0 if digest[4] % 2 == 0 else -1.0
                vector[index] += sign
            norm = math.sqrt(sum(value * value for value in vector))
            if norm:
                vector = [value / norm for value in vector]
            vectors.append([round(value, 8) for value in vector])
        return vectors

    def generate_routed(
        self,
        payload: dict[str, Any],
        response_model: type[T],
        *,
        timeout_seconds: float,
        max_retries: int,
    ) -> str:
        del timeout_seconds, max_retries
        configured = self._structured_responses.get(response_model.__name__)
        if configured is not None:
            result = response_model.model_validate(configured.model_dump())
        else:
            fields = {
                name: field.default
                for name, field in response_model.model_fields.items()
                if field.default is not None
            }
            result = response_model.model_validate(fields)
        content = result.model_dump_json()
        self.last_call_metrics = ProviderCallMetrics(
            model=str(payload.get("model") or "mock-routed"),
            latency_seconds=0.0,
            retry_count=0,
            repair_count=0,
            input_character_count=len(json.dumps(payload)),
            output_character_count=len(content),
            success=True,
            prompt_tokens=0,
            completion_tokens=0,
        )
        return content

    def fingerprint(self) -> str:
        """Expose a stable provider description for diagnostics."""

        return json.dumps(
            {
                "provider": "mock",
                "deterministic": True,
                "embedding_dimensions": self.embedding_dimensions,
            },
            sort_keys=True,
        )
