from backend.services.literature.audit import usage_stats
from backend.services.literature.human_review import HumanReviewService
from backend.services.literature.reporting import PilotReportingService


def test_stable_service_facades_expose_versioned_implementations() -> None:
    assert HumanReviewService.__name__ == "HumanReviewService"
    assert PilotReportingService.__name__ == "PilotReportingService"
    assert usage_stats([])["provider_success_calls"] == 0
