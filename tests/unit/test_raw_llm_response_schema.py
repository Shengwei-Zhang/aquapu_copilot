from backend.domain.audit_schemas import RawLLMResponse


def test_raw_llm_response_schema() -> None:
    raw = RawLLMResponse.model_validate(
        {
            "task_result": {"candidate": "A"},
            "candidates": [],
            "raw_label": "unknown",
            "explanation": None,
            "provider_extra": {"confidence": 0.4},
        }
    )
    assert raw.task_result == {"candidate": "A"}
    assert raw.model_extra == {"provider_extra": {"confidence": 0.4}}
