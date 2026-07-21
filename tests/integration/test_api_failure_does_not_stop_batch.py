"""A document failure can be isolated by the batch boundary."""

from pathlib import Path

import pytest
from pydantic import BaseModel

from backend.services.literature.llm_runner import StructuredExtractionRunner


class Result(BaseModel):
    value: str


class PerDocumentClient:
    last_call_metrics = None

    def generate_structured(self, system_prompt, user_prompt, response_model):
        del system_prompt
        if "fail" in user_prompt:
            raise RuntimeError("provider unavailable")
        return response_model(value="ok")

    def generate_text(self, system_prompt, user_prompt):
        del system_prompt, user_prompt
        return "unused"


def test_api_failure_does_not_prevent_next_document(tmp_path: Path) -> None:
    runner = StructuredExtractionRunner(
        client=PerDocumentClient(),
        model_name="mock",
        cache_dir=tmp_path / "cache",
        usage_report_path=tmp_path / "usage.csv",
    )
    common = {
        "task_type": "metadata",
        "page_range": "1",
        "table_ids": [],
        "prompt_version": "p1",
        "schema_version": "s1",
        "system_prompt": "system",
        "response_model": Result,
    }
    with pytest.raises(RuntimeError):
        runner.run(document_id="D1", user_prompt="fail", **common)
    assert runner.run(document_id="D2", user_prompt="ok", **common).value == "ok"
