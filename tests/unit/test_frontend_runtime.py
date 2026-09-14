"""Tests for the Streamlit single-process backend probe."""

from typing import Any

import frontend.runtime as runtime


class _HealthyResponse:
    status = 200

    def __enter__(self) -> "_HealthyResponse":
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


def test_local_backend_probe_uses_lightweight_liveness_endpoint(monkeypatch: Any) -> None:
    requested_urls: list[str] = []

    def urlopen(url: str, *, timeout: float) -> _HealthyResponse:
        requested_urls.append(url)
        assert timeout == 0.5
        return _HealthyResponse()

    monkeypatch.setattr(runtime.urllib.request, "urlopen", urlopen)

    assert runtime._is_healthy("http://127.0.0.1:8765") is True
    assert requested_urls == ["http://127.0.0.1:8765/api/v1/live"]
