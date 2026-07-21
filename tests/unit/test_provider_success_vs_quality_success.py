import pytest

from backend.services.literature.audit_v311 import (
    read_usage,
    usage_stats,
)

pytestmark = pytest.mark.pilot_assets


def test_provider_success_vs_quality_success() -> None:
    stats = usage_stats(read_usage())
    assert "provider_success_calls" in stats
    assert "end_to_end_quality_success_calls" in stats
    assert "successful_calls" not in stats
    assert stats["local_contract_failure_calls"] == 1
    assert stats["provider_failure_calls"] == 0
