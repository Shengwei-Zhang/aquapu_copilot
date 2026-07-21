import pytest

from backend.services.literature.audit_v311 import read_usage
from backend.services.literature.unified_export_v311 import (
    build_audit_history,
)

pytestmark = pytest.mark.pilot_assets


def test_historical_vs_latest_audit() -> None:
    audit = build_audit_history(read_usage())
    assert audit["historical_unable_to_verify_count"] == 1
    assert audit["latest_final_audit_pass_count"] == 2
    assert audit["latest_final_audit_unable_to_verify_count"] == 0
