"""Persistence for generated Markdown reports."""

import json

from sqlmodel import Session, col, func, select

from backend.domain.models import GeneratedReport
from backend.domain.reports import ReportListResponse, ReportRead, ReportSummary


class ReportRepository:
    """Store immutable report content and inventory metadata."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, report: ReportRead) -> None:
        """Persist one generated report."""

        self._session.add(
            GeneratedReport(
                report_id=report.report_id,
                report_type=report.report_type,
                title=report.title,
                created_at=report.created_at,
                markdown_content=report.markdown_content,
                artifact_path=report.artifact_path,
                source_references_json=json.dumps(report.source_references),
            )
        )
        self._session.commit()

    def get(self, report_id: str) -> ReportRead | None:
        """Return a full report."""

        record = self._session.get(GeneratedReport, report_id)
        if record is None:
            return None
        return ReportRead(
            report_id=record.report_id,
            report_type=record.report_type,
            title=record.title,
            created_at=record.created_at,
            markdown_content=record.markdown_content,
            artifact_path=record.artifact_path,
            source_references=json.loads(record.source_references_json),
        )

    def list_reports(self) -> ReportListResponse:
        """Return newest reports first."""

        total = int(self._session.exec(select(func.count()).select_from(GeneratedReport)).one())
        records = self._session.exec(
            select(GeneratedReport).order_by(col(GeneratedReport.created_at).desc())
        ).all()
        return ReportListResponse(
            total=total,
            items=[
                ReportSummary(
                    report_id=record.report_id,
                    report_type=record.report_type,
                    title=record.title,
                    created_at=record.created_at,
                )
                for record in records
            ],
        )
