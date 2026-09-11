"""Regression coverage for frontend-to-backend request behavior."""

from typing import Any

from frontend import api_client


class _FakeResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"answer": "ok"}


def test_query_assistant_waits_for_backend_provider_retry_window(
    monkeypatch: Any,
) -> None:
    captured: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _FakeResponse()

    monkeypatch.delenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", raising=False)
    monkeypatch.setattr(api_client, "_post", fake_post)

    result = api_client.query_assistant(
        "http://backend:8000/",
        question="question",
        route="structured",
        corpus_source="real",
    )

    assert result == {"answer": "ok"}
    assert captured["args"] == ("http://backend:8000/api/v1/assistant/query",)
    assert captured["kwargs"] == {
        "json": {
            "question": "question",
            "corpus_source": "real",
            "route": "structured",
        },
        "timeout": 420.0,
    }


def test_assistant_timeout_is_deployment_tunable_and_bounded(monkeypatch: Any) -> None:
    monkeypatch.setenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", "600")
    assert api_client._assistant_timeout_seconds() == 600.0

    monkeypatch.setenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", "30")
    assert api_client._assistant_timeout_seconds() == 120.0

    monkeypatch.setenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", "1200")
    assert api_client._assistant_timeout_seconds() == 900.0

    monkeypatch.setenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", "invalid")
    assert api_client._assistant_timeout_seconds() == 420.0


def test_literature_start_forwards_cumulative_budget_policy(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        captured["args"] = args
        captured["kwargs"] = kwargs
        return _FakeResponse()

    monkeypatch.setattr(api_client, "_post", fake_post)

    api_client.start_literature_job(
        "http://backend:8000/",
        job_id="JOB-1",
        mode="deepseek",
        target_stage="stage3a",
        confirm_real_api=True,
        enforce_cumulative_budget=False,
        budget={
            "max_billable_calls": 20,
            "max_input_tokens": 100_000,
            "max_output_tokens": 50_000,
        },
    )

    assert captured["args"] == (
        "http://backend:8000/api/v1/literature/jobs/JOB-1/start",
    )
    assert captured["kwargs"]["json"]["enforce_cumulative_budget"] is False


def test_literature_batch_forwards_cumulative_budget_policy(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    def fake_post(*args: Any, **kwargs: Any) -> _FakeResponse:
        captured["kwargs"] = kwargs
        return _FakeResponse()

    monkeypatch.setattr(api_client, "_post", fake_post)

    api_client.create_literature_batch(
        "http://backend:8000",
        job_ids=["JOB-1"],
        mode="deepseek",
        target_stage="stage3a",
        confirm_real_api=True,
        enforce_cumulative_budget=False,
        aggregate_budget={
            "max_billable_calls": 20,
            "max_input_tokens": 100_000,
            "max_output_tokens": 50_000,
        },
        document_budgets={
            "JOB-1": {
                "max_billable_calls": 20,
                "max_input_tokens": 100_000,
                "max_output_tokens": 50_000,
            }
        },
    )

    assert captured["kwargs"]["json"]["enforce_cumulative_budget"] is False
