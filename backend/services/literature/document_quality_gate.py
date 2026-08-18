"""Document-level hard stops and review-queue classification."""

from datetime import UTC, datetime
from pathlib import Path

from backend.domain.single_document_pipeline import (
    DocumentQualityGateResult,
    DocumentQualityMetrics,
    StageStatus,
)
from backend.services.literature.artifacts import write_json

HARD_FAILURE_FIELDS = (
    "duplicate_primary_keys",
    "orphan_foreign_keys",
    "silent_fallback_count",
    "unsupported_formal_field_count",
    "evidence_locator_missing_for_accepted_record",
    "invalid_sample_measurement_link",
    "critical_procedure_branch_conflict",
    "key_table_alignment_failure",
)

REVIEW_QUEUE_FIELDS = (
    "unable_to_verify",
    "missing_supporting_information",
    "generated_sample_ids",
    "suspected_source_typo",
    "partial_test_conditions",
    "low_quality_figure",
    "uncertain_table_orientation",
)


class DocumentQualityGate:
    """Evaluate deterministic document metrics without approving release."""

    def evaluate(
        self,
        *,
        document_id: str,
        metrics: DocumentQualityMetrics,
    ) -> DocumentQualityGateResult:
        hard_failures = [field for field in HARD_FAILURE_FIELDS if int(getattr(metrics, field)) > 0]
        if metrics.machine_audit_verdict == "failed":
            hard_failures.append("machine_audit_verdict")
        review_queue = [field for field in REVIEW_QUEUE_FIELDS if bool(getattr(metrics, field))]
        if hard_failures:
            status = StageStatus.FAILED
        elif review_queue:
            status = StageStatus.PASSED_WITH_WARNINGS
        else:
            status = StageStatus.PASSED
        return DocumentQualityGateResult(
            document_id=document_id,
            status=status,
            passed=not hard_failures,
            hard_failures=hard_failures,
            review_queue_items=review_queue,
            metrics=metrics,
            generated_at=datetime.now(UTC),
        )

    def write(
        self,
        result: DocumentQualityGateResult,
        output_dir: Path,
    ) -> tuple[Path, Path]:
        json_path = output_dir / "quality_gate.json"
        markdown_path = output_dir / "quality_gate.md"
        write_json(json_path, result.model_dump(mode="json"))
        lines = [
            "# Document Quality Gate",
            "",
            f"- document_id: `{result.document_id}`",
            f"- status: `{result.status.value}`",
            f"- passed: `{str(result.passed).lower()}`",
            "",
            "## Hard failures",
            "",
            *([f"- `{item}`" for item in result.hard_failures] or ["- none"]),
            "",
            "## Review queue",
            "",
            *([f"- `{item}`" for item in result.review_queue_items] or ["- none"]),
            "",
            "Mock output is never analysis- or modeling-eligible.",
        ]
        temporary = markdown_path.with_suffix(".md.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(markdown_path)
        return json_path, markdown_path
