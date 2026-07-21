"""Unified read-only status service for the two pilot literature documents."""

from backend.core.config import Settings
from backend.domain.pilot_operations import (
    DocumentReviewSummaryResponse,
    PilotReviewQueueResponse,
    PilotStatusResponse,
    RoutingPolicyResponse,
)
from backend.domain.unified_extraction_schemas import ReviewPriority
from backend.llm.routing.policies import load_routing_policy
from backend.llm.routing.task_types import TaskType
from backend.services.literature.human_review import (
    build_review_workbook_rows,
)
from backend.services.literature.reporting import (
    PilotReportingService,
)


class PilotOperationsService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.reporting = PilotReportingService(self.settings)

    def status(self) -> PilotStatusResponse:
        snapshot = self.reporting.create_snapshot(self.reporting.load_packages())
        report = snapshot.report
        acceptance = report["acceptance"]
        return PilotStatusResponse(
            schema_version=report["schema_version"],
            routing_policy_version=report["routing_policy_version"],
            document_ids=list(report["documents"]),
            gold_assertions_passed=acceptance["gold_assertions_passed"],
            gold_assertions_total=acceptance["gold_assertions_total"],
            pilot_machine_ready=acceptance["pilot_machine_ready"],
            pilot_human_approved=acceptance["pilot_human_approved"],
            data_release_status=acceptance["data_release_status"],
            primary_key_duplicates=acceptance["primary_key_duplicates"],
            orphan_foreign_keys=acceptance["orphan_foreign_keys"],
            unsupported_field_count=acceptance["unsupported_field_count"],
            fallback_count=acceptance["fallback_count"],
        )

    def document_review_summary(
        self,
        document_id: str,
    ) -> DocumentReviewSummaryResponse:
        packages = self.reporting.load_packages()
        package = next(
            item
            for item in packages
            if item.document.document_id == document_id
        )
        report = self.reporting.create_snapshot(packages).report
        document = report["documents"][document_id]
        core = [
            row
            for row in build_review_workbook_rows(
                [package],
                settings=self.settings,
            )["Core_Review_Units"]
        ]
        p0 = [
            row
            for row in core
            if row["priority"] == ReviewPriority.P0.value
        ]
        return DocumentReviewSummaryResponse(
            document_id=document_id,
            filename=document["filename"],
            check_results=document["check_results"],
            p0_total=len(p0),
            p0_open=sum(
                row["review_status"] not in {"approved", "modified"}
                for row in p0
            ),
            review_unit_count=len(core),
            latest_final_audit_verdict=document[
                "latest_final_audit_verdict"
            ],
        )

    def review_queue(self) -> PilotReviewQueueResponse:
        rows = build_review_workbook_rows(
            self.reporting.load_packages(),
            settings=self.settings,
        )["Core_Review_Units"]
        return PilotReviewQueueResponse(total=len(rows), items=rows)

    def routing_policy(self) -> RoutingPolicyResponse:
        policy = load_routing_policy(self.settings)
        procedure = policy.profile(
            TaskType.PROCEDURE_BRANCH_RECONSTRUCTION
        )
        return RoutingPolicyResponse(
            version=policy.version,
            flash_model=policy.flash_model,
            pro_model=policy.pro_model,
            allow_model_fallback=policy.allow_model_fallback,
            procedure_branch_default={
                "model": policy.pro_model,
                "thinking_mode": procedure.thinking.value,
                "reasoning_effort": procedure.reasoning_effort,
                "max_output_tokens": procedure.max_output_tokens,
                "complexity_escalation_threshold": 5,
            },
        )
