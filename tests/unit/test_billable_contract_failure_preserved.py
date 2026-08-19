from pathlib import Path

import pytest

from backend.domain.audit_schemas import SchemaContractStatus
from backend.services.literature.audit_v311 import migrate_v31_real_usage

pytestmark = pytest.mark.artifact_data(
    "data/evaluation/deepseek_real_route_validation.json"
)


def test_billable_contract_failure_preserved() -> None:
    records = migrate_v31_real_usage(
        Path("data/evaluation/deepseek_real_route_validation.json")
    )
    failed = [
        item
        for item in records
        if item.failure_type == "local_schema_too_narrow"
    ]
    assert len(failed) == 1
    assert failed[0].billable_api_call
    assert not failed[0].included_in_quality_metrics
    assert (
        failed[0].schema_contract_status
        == SchemaContractStatus.FAILED_LOCAL_CONTRACT
    )
    retry = next(
        item
        for item in records
        if item.retry_parent_request_id == failed[0].request_id
    )
    assert retry.included_in_quality_metrics
