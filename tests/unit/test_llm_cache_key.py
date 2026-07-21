"""LLM cache identity."""

from backend.services.literature.llm_runner import build_llm_cache_key


def test_llm_cache_key_changes_with_prompt_or_model() -> None:
    common = {
        "document_id": "DOC",
        "task_type": "metadata",
        "page_range": "1-3",
        "table_ids": ["T1"],
        "input_content_hash": "abc",
        "schema_version": "s1",
    }
    first = build_llm_cache_key(**common, prompt_version="p1", model_name="m1")
    second = build_llm_cache_key(**common, prompt_version="p2", model_name="m1")
    third = build_llm_cache_key(**common, prompt_version="p1", model_name="m2")
    assert len({first, second, third}) == 3
