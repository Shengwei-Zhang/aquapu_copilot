from backend.domain.audit_schemas import (
    ApiStatus,
    AuditVerdict,
    EvidenceSufficiency,
    LLMCallRecord,
    SchemaContractStatus,
)


def test_audit_status_separation() -> None:
    record = LLMCallRecord(
        request_id="r1",
        task_type="final_machine_audit",
        document_id="doc",
        thinking_mode="enabled",
        api_called=True,
        api_status=ApiStatus.SUCCESS,
        schema_contract_status=SchemaContractStatus.PASSED,
        evidence_sufficiency=EvidenceSufficiency.INSUFFICIENT,
        audit_verdict=AuditVerdict.UNABLE_TO_VERIFY,
    )
    assert record.api_status == ApiStatus.SUCCESS
    assert record.audit_verdict != AuditVerdict.FAILED
