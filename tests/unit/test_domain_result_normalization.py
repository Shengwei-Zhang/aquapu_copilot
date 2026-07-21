from backend.domain.audit_schemas import (
    RawLLMResponse,
    SchemaContractStatus,
)
from backend.services.literature.audit_v311 import (
    normalize_raw_llm_response,
)


def test_domain_result_normalization() -> None:
    raw = RawLLMResponse.model_validate(
        {
            "task_result": {"status": "ambiguous"},
            "unsupported_claims": ["invented yield"],
            "extra_field": 1,
        }
    )
    result = normalize_raw_llm_response(raw)
    assert result.rejected_fields == ["extra_field"]
    assert result.unsupported_fields == ["invented yield"]
    assert (
        result.schema_contract_status
        == SchemaContractStatus.FAILED_BUSINESS_VALIDATION
    )
    assert result.review_required
