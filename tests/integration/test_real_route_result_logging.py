from pathlib import Path

import pytest

from backend.domain.audit_schemas import SchemaContractStatus
from backend.services.literature.audit_v311 import migrate_v31_real_usage

pytestmark = pytest.mark.artifact_data(
    "data/evaluation/deepseek_real_route_validation.json"
)


def test_real_route_result_logging() -> None:
    records = migrate_v31_real_usage(
        Path("data/evaluation/deepseek_real_route_validation.json")
    )
    assert sum(item.billable_api_call for item in records) >= 5
    assert any(
        item.schema_contract_status
        == SchemaContractStatus.FAILED_LOCAL_CONTRACT
        for item in records
    )
    assert all(not item.route_override for item in records)
