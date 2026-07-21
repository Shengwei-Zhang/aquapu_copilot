"""Identical extraction input must not call the provider twice."""

from pathlib import Path

from pydantic import BaseModel

from backend.services.literature.llm_runner import StructuredExtractionRunner


class Result(BaseModel):
    value: str


class CountingClient:
    last_call_metrics = None

    def __init__(self) -> None:
        self.calls = 0

    def generate_structured(self, system_prompt, user_prompt, response_model):
        del system_prompt, user_prompt
        self.calls += 1
        return response_model(value="cached")

    def generate_text(self, system_prompt, user_prompt):
        del system_prompt, user_prompt
        return "unused"


def test_resume_uses_llm_cache(tmp_path: Path) -> None:
    client = CountingClient()
    runner = StructuredExtractionRunner(
        client=client,
        model_name="mock",
        cache_dir=tmp_path / "cache",
        usage_report_path=tmp_path / "usage.csv",
    )
    arguments = {
        "document_id": "DOC",
        "task_type": "metadata",
        "page_range": "1-3",
        "table_ids": [],
        "prompt_version": "p1",
        "schema_version": "s1",
        "system_prompt": "system",
        "user_prompt": "same content",
        "response_model": Result,
    }
    runner.run(**arguments)
    runner.run(**arguments)
    assert client.calls == 1
