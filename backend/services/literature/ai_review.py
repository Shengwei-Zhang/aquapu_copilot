"""Independent AI-review workflow with a strict human-approval boundary."""

import csv
import hashlib
import json
import shutil
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from openpyxl import load_workbook

from backend.core.config import Settings
from backend.domain.ai_review import (
    AIReviewFollowupResolution,
    AIReviewMetadata,
    AIReviewReadiness,
)
from backend.domain.unified_extraction_schemas import DataReleaseState
from backend.services.literature.human_review_v311 import (
    SHEET_NAMES,
    _apply_review_rows,
    _ensure_headers,
    _header_map,
    _review_units,
    _sheet_rows,
    validate_review_workbook,
)

AI_REVIEW_MODEL = "GPT-5.6 Thinking"
AI_REVIEW_TYPE = "independent_ai_review"
AI_REVIEW_STAGE = "independent_ai_review"
AI_REVIEWER_ALIASES = {
    "gpt-5.6",
    "gpt-5.6 thinking",
    "gpt-5.6 assisted review",
    "gpt 5.6",
    "gpt 5.6 thinking",
}
AI_ALLOWED_STATUSES = {
    "not_reviewed",
    "approved",
    "modified",
    "rejected",
    "needs_followup",
    "accepted_with_risk",
}
AI_REVIEW_FIELDS = {
    "review_status",
    "reviewer",
    "reviewed_at",
    "review_comment",
    "original_value",
    "approved_value",
    "change_reason",
    "evidence_checked",
    "source_page_checked",
    "review_evidence",
    "review_source_pages",
    "followup_resolution",
    "analysis_eligibility",
    "exclusion_reason",
    "modeling_eligibility",
    "requires_human_signoff",
}
AI_REVIEW_COLUMNS = (
    "ai_review_status",
    "ai_reviewer_type",
    "ai_review_model",
    "ai_review_type",
    "ai_reviewed_at",
    "ai_review_comment",
    "ai_original_value",
    "ai_approved_value",
    "ai_change_reason",
    "ai_evidence_checked",
    "ai_source_page_checked",
    "ai_risk_flag",
    "ai_needs_followup",
    "ai_candidate_eligible",
    "analysis_eligibility",
    "exclusion_reason",
    "modeling_eligibility",
    "requires_human_signoff",
    "ai_review_completed",
    "final_human_signoff",
    "pilot_human_approved",
    "data_release_status",
    "analysis_sandbox_ready",
    "modeling_ready",
)
AI_LOG_HEADERS = (
    "log_id",
    "review_unit_id",
    "document_id",
    "entity_type",
    "entity_id",
    "priority",
    "old_status",
    "new_status",
    "review_actor_type",
    "review_actor",
    "review_stage",
    "reviewed_at",
    "comment",
    "original_value",
    "approved_value",
    "change_reason",
    "evidence_checked",
    "source_page_checked",
    "review_evidence",
    "review_source_pages",
    "followup_resolution",
    "analysis_eligibility",
    "exclusion_reason",
    "modeling_eligibility",
    "requires_human_signoff",
    "decision_hash",
)
HETEROGENEOUS_FIELDS = (
    "document_id",
    "filename",
    "language",
    "document_type",
    "pdf_quality",
    "page_count",
    "has_tables",
    "has_cross_page_tables",
    "figure_dependency",
    "has_explicit_sample_ids",
    "has_supporting_information",
    "procedure_complexity",
    "unit_complexity",
    "expected_difficulty",
    "selection_reason",
    "processing_status",
    "machine_audit_status",
    "ai_review_status",
    "human_spot_check_status",
    "analysis_release_status",
)


class AIReviewService:
    """Application service for private AI review and sandbox candidates."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def is_ai_review(self, path: Path) -> bool:
        return is_ai_review_workbook(path)

    def validate(self, path: Path) -> list[dict[str, object]]:
        return validate_ai_review_workbook(path, settings=self.settings)

    def readiness(self, path: Path) -> dict[str, Any]:
        return validate_ai_review_apply_readiness(
            path,
            settings=self.settings,
        )

    def sync_log(self, path: Path) -> int:
        return sync_ai_review_log(path)

    def resolve_followup(
        self,
        path: Path,
        resolution: AIReviewFollowupResolution,
    ) -> dict[str, Any]:
        return resolve_ai_review_followup(path, resolution)

    def apply(
        self,
        *,
        review_workbook: Path,
        source_workbook: Path,
        output: Path,
    ) -> dict[str, Any]:
        return apply_ai_review(
            review_workbook=review_workbook,
            source_workbook=source_workbook,
            output=output,
            settings=self.settings,
        )


def resolve_ai_review_followup(
    path: Path,
    resolution: AIReviewFollowupResolution,
) -> dict[str, Any]:
    """Atomically apply one evidence-backed AI follow-up decision."""

    before_checksum = _sha256(path)
    workbook = load_workbook(path, data_only=False)
    matched = 0
    previous_status: str | None = None
    previous_comment: str | None = None
    fields = (
        "review_status",
        "reviewer",
        "reviewed_at",
        "review_comment",
        "original_value",
        "approved_value",
        "change_reason",
        "evidence_checked",
        "source_page_checked",
        "review_evidence",
        "review_source_pages",
        "followup_resolution",
        "analysis_eligibility",
        "exclusion_reason",
        "modeling_eligibility",
        "requires_human_signoff",
    )
    values = {
        "review_status": resolution.final_status,
        "reviewer": AI_REVIEW_MODEL,
        "reviewed_at": resolution.resolved_at.isoformat(),
        "review_comment": resolution.review_comment,
        "original_value": _excel_json(resolution.original_value),
        "approved_value": _excel_json(resolution.approved_value),
        "change_reason": resolution.change_reason,
        "evidence_checked": bool(resolution.evidence),
        "source_page_checked": bool(resolution.source_pages),
        "review_evidence": json.dumps(
            resolution.evidence,
            ensure_ascii=False,
            sort_keys=True,
        ),
        "review_source_pages": json.dumps(resolution.source_pages),
        "followup_resolution": True,
        "analysis_eligibility": resolution.analysis_eligibility,
        "exclusion_reason": resolution.exclusion_reason,
        "modeling_eligibility": resolution.modeling_eligibility,
        "requires_human_signoff": resolution.requires_human_signoff,
    }
    for sheet_name in ("Core_Review_Units", "Exception_Review"):
        sheet = workbook[sheet_name]
        headers = _ensure_headers(sheet, fields)
        for row_number, row in enumerate(
            _sheet_rows(sheet),
            start=2,
        ):
            if row.get("review_unit_id") != resolution.review_unit_id:
                continue
            if previous_status is None:
                previous_status = str(row.get("review_status") or "")
                previous_comment = str(row.get("review_comment") or "")
            for field, value in values.items():
                sheet.cell(row_number, headers[field]).value = value
            matched += 1
    if matched != 2:
        raise LookupError(
            f"Expected follow-up in two review sheets; found {matched}."
        )
    with TemporaryDirectory(
        dir=path.parent,
        prefix=".ai-followup-",
    ) as directory:
        temporary = Path(directory) / path.name
        workbook.save(temporary)
        temporary.replace(path)
    state = {
        **resolution.model_dump(mode="json"),
        "previous_status": previous_status,
        "previous_comment": previous_comment,
        "review_workbook_checksum_before": before_checksum,
        "review_workbook_checksum_after": _sha256(path),
        "real_api_called": False,
        "literature_reextracted": False,
        "human_signoff": False,
    }
    state_path = path.parent / "ai_review_followup_state.json"
    state_path.write_text(
        json.dumps(state, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return state


def is_ai_review_workbook(path: Path) -> bool:
    """Identify an AI workbook without trusting a human-review label."""

    if not path.is_file():
        return False
    workbook = load_workbook(path, read_only=True, data_only=False)
    if "Core_Review_Units" not in workbook.sheetnames:
        return False
    for row in _sheet_rows(workbook["Core_Review_Units"]):
        reviewer = str(row.get("reviewer") or "").strip().casefold()
        if reviewer in AI_REVIEWER_ALIASES:
            return True
    return False


def validate_ai_review_workbook(
    path: Path,
    *,
    settings: Settings | None = None,
) -> list[dict[str, object]]:
    """Validate AI review semantics using canonical template controls."""

    settings = settings or Settings()
    workbook = load_workbook(path, data_only=False)
    template_path = settings.review_path(
        settings.pilot_review_template_name
    )
    semantic_rows = _semantic_validation_rows(
        workbook,
        template_path=template_path,
    )
    with TemporaryDirectory() as directory:
        normalized = Path(directory) / "normalized_ai_review.xlsx"
        _normalize_ai_review_controls(
            review_path=path,
            template_path=template_path,
            output=normalized,
        )
        control_rows = validate_review_workbook(
            normalized,
            settings=settings,
        )
    return [
        *control_rows,
        {
            "check_code": "canonical_formula_controls_rehydrated",
            "passed": True,
            "details": (
                "Canonical template controls validated in a private "
                "temporary copy; the AI input was not overwritten."
            ),
        },
        *semantic_rows,
    ]


def validate_ai_review_apply_readiness(
    path: Path,
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Return AI sandbox readiness while always denying human release."""

    settings = settings or Settings()
    rows = validate_ai_review_workbook(path, settings=settings)
    failures = [
        str(row["check_code"])
        for row in rows
        if not bool(row["passed"])
    ]
    stats = ai_review_statistics(path)
    blocking = list(stats["blocking_issue_ids"])
    ai_gate = not failures and not blocking
    readiness = AIReviewReadiness(
        status="not_ready_for_human_release",
        validation_passed=not failures,
        ai_review_gate_passed=ai_gate,
        analysis_sandbox_ready=ai_gate,
        blocking_issues=blocking,
        validation_failures=failures,
    )
    payload = readiness.model_dump(mode="json")
    payload["review_model"] = AI_REVIEW_MODEL
    payload["needs_followup_count"] = stats["needs_followup_count"]
    return payload


def ai_review_statistics(path: Path) -> dict[str, Any]:
    """Compute review statistics from the canonical core-unit sheet."""

    workbook = load_workbook(path, read_only=True, data_only=False)
    rows = [
        row
        for row in _sheet_rows(workbook["Core_Review_Units"])
        if row.get("review_unit_id")
    ]
    counts = Counter(
        (
            str(row.get("priority") or ""),
            str(row.get("review_status") or ""),
        )
        for row in rows
    )
    followups = [
        {
            "review_unit_id": str(row.get("review_unit_id")),
            "priority": str(row.get("priority")),
            "reason": str(row.get("review_comment") or ""),
        }
        for row in rows
        if row.get("review_status") == "needs_followup"
    ]
    blocking = [
        str(row.get("review_unit_id"))
        for row in rows
        if row.get("priority") == "P0"
        and row.get("review_status")
        in {"not_reviewed", "needs_followup", "rejected"}
    ]
    return {
        "total": len(rows),
        "P0_total": sum(priority == "P0" for priority, _ in counts.elements()),
        "P0_approved": counts[("P0", "approved")],
        "P0_modified": counts[("P0", "modified")],
        "P0_accepted_with_risk": counts[
            ("P0", "accepted_with_risk")
        ],
        "P0_needs_followup": counts[("P0", "needs_followup")],
        "P0_rejected": counts[("P0", "rejected")],
        "P1_total": sum(priority == "P1" for priority, _ in counts.elements()),
        "P1_approved": counts[("P1", "approved")],
        "P1_modified": counts[("P1", "modified")],
        "P1_accepted_with_risk": counts[
            ("P1", "accepted_with_risk")
        ],
        "P1_needs_followup": counts[("P1", "needs_followup")],
        "P1_rejected": counts[("P1", "rejected")],
        "modified_count": sum(
            status == "modified" for _, status in counts.elements()
        ),
        "accepted_with_risk_count": sum(
            status == "accepted_with_risk"
            for _, status in counts.elements()
        ),
        "needs_followup_count": len(followups),
        "rejected_count": sum(
            status == "rejected" for _, status in counts.elements()
        ),
        "blocking_issue_count": len(blocking),
        "blocking_issue_ids": blocking,
        "needs_followup": followups,
    }


def sync_ai_review_log(path: Path) -> int:
    """Append normalized LLM decisions to a private, idempotent AI log."""

    workbook = load_workbook(path, read_only=True, data_only=False)
    current = [
        row
        for row in _sheet_rows(workbook["Core_Review_Units"])
        if row.get("review_unit_id")
        and row.get("review_status") != "not_reviewed"
    ]
    log_path = path.parent / "ai_review_log.csv"
    state_path = path.parent / "ai_review_sync_state.json"
    _ensure_ai_log_schema(log_path)
    existing_hashes: set[str] = set()
    if log_path.is_file():
        with log_path.open(encoding="utf-8", newline="") as handle:
            existing_hashes = {
                str(row.get("decision_hash"))
                for row in csv.DictReader(handle)
                if row.get("decision_hash")
            }
    append_rows: list[dict[str, Any]] = []
    for row in current:
        decision_hash = _decision_hash(row)
        if decision_hash in existing_hashes:
            continue
        append_rows.append(
            {
                "log_id": f"AILOG-{decision_hash[:16]}",
                "review_unit_id": row.get("review_unit_id"),
                "document_id": row.get("document_id"),
                "entity_type": row.get("entity_type"),
                "entity_id": row.get("entity_id"),
                "priority": row.get("priority"),
                "old_status": "not_reviewed",
                "new_status": row.get("review_status"),
                "review_actor_type": "llm",
                "review_actor": AI_REVIEW_MODEL,
                "review_stage": AI_REVIEW_STAGE,
                "reviewed_at": row.get("reviewed_at"),
                "comment": row.get("review_comment"),
                "original_value": row.get("original_value"),
                "approved_value": row.get("approved_value"),
                "change_reason": row.get("change_reason"),
                "evidence_checked": row.get("evidence_checked"),
                "source_page_checked": row.get("source_page_checked"),
                "review_evidence": row.get("review_evidence"),
                "review_source_pages": row.get(
                    "review_source_pages"
                ),
                "followup_resolution": row.get(
                    "followup_resolution"
                ),
                "analysis_eligibility": row.get(
                    "analysis_eligibility"
                ),
                "exclusion_reason": row.get("exclusion_reason"),
                "modeling_eligibility": row.get(
                    "modeling_eligibility"
                ),
                "requires_human_signoff": row.get(
                    "requires_human_signoff"
                ),
                "decision_hash": decision_hash,
            }
        )
    if append_rows:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not log_path.exists()
        with log_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=AI_LOG_HEADERS)
            if write_header:
                writer.writeheader()
            writer.writerows(append_rows)
    state = _read_json(state_path)
    runs = list(state.get("sync_runs", []))
    runs.append(
        {
            "run_number": len(runs) + 1,
            "appended_rows": len(append_rows),
            "completed_at": datetime.now(UTC).isoformat(),
        }
    )
    state_path.write_text(
        json.dumps(
            {
                "review_actor_type": "llm",
                "review_actor": AI_REVIEW_MODEL,
                "review_stage": AI_REVIEW_STAGE,
                "sync_runs": runs,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return len(append_rows)


def apply_ai_review(
    *,
    review_workbook: Path,
    source_workbook: Path,
    output: Path,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Create a private AI-reviewed candidate without human approval."""

    settings = settings or Settings()
    if output.resolve() in {
        source_workbook.resolve(),
        review_workbook.resolve(),
    }:
        raise ValueError("AI-reviewed output must be a new workbook.")
    validation = validate_ai_review_workbook(
        review_workbook,
        settings=settings,
    )
    failures = [
        str(row["check_code"])
        for row in validation
        if not bool(row["passed"])
    ]
    if failures:
        raise ValueError("ai_review_invalid:" + ",".join(failures))
    source_checksum = _sha256(source_workbook)
    template_path = settings.review_path(
        settings.pilot_review_template_name
    )
    template_checksum = _sha256(template_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    review = load_workbook(review_workbook, data_only=False)
    units = _review_units(review)
    readiness = validate_ai_review_apply_readiness(
        review_workbook,
        settings=settings,
    )
    with TemporaryDirectory(
        dir=output.parent,
        prefix=".apply-ai-",
    ) as directory:
        temporary = Path(directory) / output.name
        shutil.copy2(source_workbook, temporary)
        target = load_workbook(temporary)
        _apply_review_rows(
            target=target,
            review=review,
            review_units=units,
            fields=AI_REVIEW_COLUMNS,
            writer=_write_ai_review_fields,
            pilot_approved=False,
        )
        _write_candidate_metadata(
            target,
            analysis_sandbox_ready=bool(
                readiness["analysis_sandbox_ready"]
            ),
        )
        target.save(temporary)
        load_workbook(temporary, read_only=True).close()
        if _sha256(source_workbook) != source_checksum:
            raise RuntimeError("Source workbook changed during apply-ai.")
        if _sha256(template_path) != template_checksum:
            raise RuntimeError(
                "Review template changed during apply-ai."
            )
        temporary.replace(output)
    stats = ai_review_statistics(review_workbook)
    paths = _write_ai_review_artifacts(
        review_workbook=review_workbook,
        source_workbook=source_workbook,
        output=output,
        validation=validation,
        readiness=readiness,
        stats=stats,
        source_unchanged=True,
        template_unchanged=True,
        settings=settings,
    )
    heterogeneous = write_heterogeneous_pilot_manifest(settings)
    heterogeneous_batch = write_heterogeneous_pilot_batch_1(settings)
    return {
        "output": output,
        "metadata": paths["metadata"],
        "report": paths["report"],
        "summary": paths["summary"],
        "attestation": paths["attestation"],
        "followup_report": paths["followup_report"],
        "heterogeneous_manifest": heterogeneous,
        "heterogeneous_batch": heterogeneous_batch,
        "readiness": readiness,
        "statistics": stats,
    }


def write_heterogeneous_pilot_manifest(settings: Settings) -> Path:
    """Create selection placeholders without processing any literature."""

    output = settings.evaluation_path(
        "heterogeneous_pilot_manifest_template.csv"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=HETEROGENEOUS_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        for index in range(1, 11):
            writer.writerow(
                {
                    "document_id": f"TO_BE_SELECTED_{index:02d}",
                    "processing_status": "selected",
                    "machine_audit_status": "not_started",
                    "ai_review_status": "not_started",
                    "human_spot_check_status": "not_performed",
                    "analysis_release_status": "excluded",
                }
            )
    return output


def write_heterogeneous_pilot_batch_1(settings: Settings) -> Path:
    """Write a three-document execution plan without running extraction."""

    template = settings.evaluation_path(
        "heterogeneous_pilot_manifest_template.csv"
    )
    with template.open(encoding="utf-8", newline="") as handle:
        headers = tuple(csv.DictReader(handle).fieldnames or ())
    if headers != HETEROGENEOUS_FIELDS:
        raise ValueError("Heterogeneous pilot template schema mismatch.")
    rows = (
        {
            "document_id": "LIT-1424950D5CED",
            "filename": "polymers-08-00318.pdf",
            "language": "en",
            "document_type": "journal_article",
            "pdf_quality": "digital_text",
            "page_count": 11,
            "has_tables": "to_verify",
            "has_cross_page_tables": "to_verify",
            "figure_dependency": "to_assess",
            "has_explicit_sample_ids": "to_verify",
            "has_supporting_information": "to_verify",
            "procedure_complexity": "medium_expected",
            "unit_complexity": "medium_expected",
            "expected_difficulty": "medium",
            "selection_reason": (
                "Ordinary English journal control with a searchable "
                "digital text layer."
            ),
        },
        {
            "document_id": "LIT-D2F731304021",
            "filename": (
                "高含固量阴离子水性聚氨酯鞋用胶黏剂的制备及其黏结"
                "和成膜作用机理研究_王磊.pdf"
            ),
            "language": "zh",
            "document_type": "thesis",
            "pdf_quality": "mixed_text_layer",
            "page_count": 130,
            "has_tables": "to_verify",
            "has_cross_page_tables": "to_verify",
            "figure_dependency": "high_expected",
            "has_explicit_sample_ids": "to_verify",
            "has_supporting_information": "not_applicable_expected",
            "procedure_complexity": "high_expected",
            "unit_complexity": "high_expected",
            "expected_difficulty": "high",
            "selection_reason": (
                "Long Chinese thesis selected for multi-chapter, "
                "multi-series, and procedure-complexity coverage."
            ),
        },
        {
            "document_id": "LIT-EF260825E03E",
            "filename": (
                "低黏度高粘结强度水性聚氨酯胶黏剂的制备及放大工艺"
                "研究_赵贺强.pdf"
            ),
            "language": "zh",
            "document_type": "thesis",
            "pdf_quality": "scanned_or_low_text_density",
            "page_count": 81,
            "has_tables": "to_verify",
            "has_cross_page_tables": "to_verify",
            "figure_dependency": "high_expected",
            "has_explicit_sample_ids": "to_verify",
            "has_supporting_information": "not_applicable_expected",
            "procedure_complexity": "high_expected",
            "unit_complexity": "high_expected",
            "expected_difficulty": "very_high",
            "selection_reason": (
                "Low-text-density PDF selected to test OCR and possible "
                "cross-page table handling."
            ),
        },
    )
    output = settings.evaluation_path(
        "heterogeneous_pilot_batch_1.csv"
    )
    literature_dir = (
        settings.project_root / "data/real_data/literature"
    )
    missing = [
        str(row["filename"])
        for row in rows
        if not (literature_dir / str(row["filename"])).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Selected heterogeneous pilot files are missing: "
            + ",".join(missing)
        )
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=HETEROGENEOUS_FIELDS,
            lineterminator="\n",
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    **row,
                    "processing_status": "selected",
                    "machine_audit_status": "not_started",
                    "ai_review_status": "not_started",
                    "human_spot_check_status": "not_performed",
                    "analysis_release_status": "excluded",
                }
            )
    return output


def _semantic_validation_rows(
    workbook: Any,
    *,
    template_path: Path,
) -> list[dict[str, object]]:
    sheets_present = all(name in workbook.sheetnames for name in SHEET_NAMES)
    core = (
        _sheet_rows(workbook["Core_Review_Units"])
        if "Core_Review_Units" in workbook.sheetnames
        else []
    )
    reviewed = [
        row
        for row in core
        if row.get("review_status") != "not_reviewed"
    ]
    statuses = {
        str(row.get("review_status") or "")
        for row in reviewed
    }
    reviewers_valid = all(
        str(row.get("reviewer") or "").strip().casefold()
        in AI_REVIEWER_ALIASES
        for row in reviewed
    )
    timestamps_valid = all(
        _valid_timestamp(row.get("reviewed_at")) for row in reviewed
    )
    modified = [
        row for row in reviewed if row.get("review_status") == "modified"
    ]
    risks = [
        row
        for row in reviewed
        if row.get("review_status") == "accepted_with_risk"
    ]
    followups = [
        row
        for row in reviewed
        if row.get("review_status") == "needs_followup"
    ]
    resolved_followups = [
        row
        for row in reviewed
        if row.get("followup_resolution") is True
    ]
    evidence_valid = all(
        isinstance(row.get("evidence_checked"), bool)
        and isinstance(row.get("source_page_checked"), bool)
        for row in reviewed
    )
    document_gate_safe = all(
        row.get("document_review_status") != "approved"
        and row.get("approval_gate_passed") is not True
        for row in _sheet_rows(workbook["Document_Review"])
    )
    template_exists = template_path.is_file()
    machine_differences = (
        _machine_review_field_differences(
            workbook,
            load_workbook(template_path, data_only=False),
        )
        if template_exists
        else [("template", "missing", "template")]
    )
    machine_fields_quarantined = all(
        field in {"raw_json", "title"}
        for _, _, field in machine_differences
    )
    return [
        _check("ai_required_sheets_present", sheets_present),
        _check(
            "ai_review_status_allowed",
            statuses.issubset(AI_ALLOWED_STATUSES),
            ",".join(sorted(statuses)),
        ),
        _check("ai_reviewer_is_llm", reviewers_valid),
        _check("ai_reviewed_at_valid", timestamps_valid),
        _check(
            "ai_modified_fields_complete",
            all(
                row.get("original_value") not in {None, ""}
                and row.get("approved_value") not in {None, ""}
                and bool(str(row.get("change_reason") or "").strip())
                and row.get("evidence_checked") is True
                and row.get("source_page_checked") is True
                for row in modified
            ),
            f"modified={len(modified)}",
        ),
        _check(
            "ai_risk_notes_present",
            all(
                bool(str(row.get("review_comment") or "").strip())
                for row in risks
            ),
            f"accepted_with_risk={len(risks)}",
        ),
        _check(
            "ai_followup_reasons_present",
            all(
                bool(str(row.get("review_comment") or "").strip())
                for row in followups
            ),
            f"needs_followup={len(followups)}",
        ),
        _check(
            "ai_followup_resolution_evidence_complete",
            all(
                bool(str(row.get("review_evidence") or "").strip())
                and bool(
                    str(row.get("review_source_pages") or "").strip()
                )
                and row.get("evidence_checked") is True
                and row.get("source_page_checked") is True
                for row in resolved_followups
            ),
            f"resolved_followups={len(resolved_followups)}",
        ),
        _check("ai_evidence_flags_valid", evidence_valid),
        _check("document_approval_gate_not_bypassed", document_gate_safe),
        _check(
            "ai_machine_field_changes_quarantined",
            machine_fields_quarantined,
            f"restored_from_template={len(machine_differences)}",
        ),
        _check(
            "ai_p0_p1_statistics_computable",
            any(row.get("priority") == "P0" for row in core)
            and any(row.get("priority") == "P1" for row in core),
        ),
    ]


def _normalize_ai_review_controls(
    *,
    review_path: Path,
    template_path: Path,
    output: Path,
) -> None:
    if not template_path.is_file():
        raise FileNotFoundError(template_path)
    shutil.copy2(template_path, output)
    review = load_workbook(review_path, data_only=False)
    target = load_workbook(output)
    for sheet_name in (
        "Document_Review",
        "Core_Review_Units",
        "Table_Review",
        "Procedure_Branch_Review",
        "Test_Method_Review",
        "Figure_Review",
        "Observation_Review",
        "Exception_Review",
    ):
        source_sheet = review[sheet_name]
        target_sheet = target[sheet_name]
        key = (
            "document_id"
            if sheet_name == "Document_Review"
            else "review_unit_id"
        )
        source_rows = {
            str(row.get(key)): row
            for row in _sheet_rows(source_sheet)
            if row.get(key)
        }
        target_headers = _header_map(target_sheet)
        for row_number, row in enumerate(
            _sheet_rows(target_sheet),
            start=2,
        ):
            reviewed = source_rows.get(str(row.get(key)))
            if not reviewed:
                continue
            fields = (
                {
                    "document_review_status",
                    "reviewer",
                    "reviewed_at",
                    "review_comment",
                }
                if sheet_name == "Document_Review"
                else AI_REVIEW_FIELDS
            )
            for field in fields:
                if field not in target_headers:
                    continue
                value = reviewed.get(field)
                if field == "reviewer" and value:
                    value = AI_REVIEW_MODEL
                target_sheet.cell(
                    row_number,
                    target_headers[field],
                ).value = value
    target.save(output)


def _machine_review_field_differences(
    workbook: Any,
    template: Any,
) -> list[tuple[str, str, str]]:
    differences: list[tuple[str, str, str]] = []
    ignored = {
        *AI_REVIEW_FIELDS,
        "P0_open",
        "P1_open",
        "high_risk_issue_count",
        "document_review_status",
        "approval_gate_passed",
    }
    for sheet_name in (
        "Document_Review",
        "Core_Review_Units",
        "Table_Review",
        "Procedure_Branch_Review",
        "Test_Method_Review",
        "Figure_Review",
        "Observation_Review",
        "Exception_Review",
    ):
        key = (
            "document_id"
            if sheet_name == "Document_Review"
            else "review_unit_id"
        )
        actual = {
            str(row.get(key)): row
            for row in _sheet_rows(workbook[sheet_name])
            if row.get(key)
        }
        expected = {
            str(row.get(key)): row
            for row in _sheet_rows(template[sheet_name])
            if row.get(key)
        }
        if set(actual) != set(expected):
            differences.append((sheet_name, "<row-set>", "<row-set>"))
            continue
        for row_id, actual_row in actual.items():
            expected_row = expected[row_id]
            for field, expected_value in expected_row.items():
                if field in ignored:
                    continue
                if not _equivalent(actual_row.get(field), expected_value):
                    differences.append((sheet_name, row_id, field))
    return differences


def _write_ai_review_fields(
    sheet: Any,
    row_number: int,
    headers: dict[str, int],
    review_row: dict[str, Any],
    _pilot_approved: bool,
) -> None:
    status = str(review_row.get("review_status") or "not_reviewed")
    inherited = bool(
        review_row.get("review_inheritance_source_type")
    )
    modified_complete = (
        status == "modified"
        and not inherited
        and review_row.get("original_value") not in {None, ""}
        and review_row.get("approved_value") not in {None, ""}
        and bool(str(review_row.get("change_reason") or "").strip())
        and review_row.get("evidence_checked") is True
        and review_row.get("source_page_checked") is True
    )
    excluded = status in {"needs_followup", "rejected", "not_reviewed"}
    exclusion_reason = review_row.get("exclusion_reason")
    if excluded and not exclusion_reason:
        exclusion_reason = (
            "unresolved_evidence_gap"
            if status == "needs_followup"
            else f"ai_review_status_{status}"
        )
    values = {
        "ai_review_status": status,
        "ai_reviewer_type": "llm",
        "ai_review_model": AI_REVIEW_MODEL,
        "ai_review_type": AI_REVIEW_TYPE,
        "ai_reviewed_at": review_row.get("reviewed_at"),
        "ai_review_comment": review_row.get("review_comment"),
        "ai_original_value": review_row.get("original_value"),
        "ai_approved_value": (
            review_row.get("approved_value") if modified_complete else None
        ),
        "ai_change_reason": review_row.get("change_reason"),
        "ai_evidence_checked": review_row.get("evidence_checked"),
        "ai_source_page_checked": review_row.get("source_page_checked"),
        "ai_risk_flag": status == "accepted_with_risk",
        "ai_needs_followup": status == "needs_followup",
        "ai_candidate_eligible": status
        in {"approved", "modified", "accepted_with_risk"}
        and status != "modified"
        or modified_complete,
        "analysis_eligibility": (
            "excluded"
            if excluded
            else str(
                review_row.get("analysis_eligibility")
                or "included"
            )
        ),
        "exclusion_reason": exclusion_reason,
        "modeling_eligibility": "excluded",
        "requires_human_signoff": True,
        "ai_review_completed": True,
        "final_human_signoff": False,
        "pilot_human_approved": False,
        "data_release_status": (
            DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
        ),
        "analysis_sandbox_ready": True,
        "modeling_ready": False,
    }
    for field in AI_REVIEW_COLUMNS:
        sheet.cell(row_number, headers[field]).value = values[field]


def _write_candidate_metadata(
    workbook: Any,
    *,
    analysis_sandbox_ready: bool,
) -> None:
    if "AI_Review_Metadata" in workbook.sheetnames:
        del workbook["AI_Review_Metadata"]
    sheet = workbook.create_sheet("AI_Review_Metadata", 0)
    sheet.append(["key", "value"])
    values = {
        "reviewer_type": "llm",
        "reviewer_name": AI_REVIEW_MODEL,
        "review_type": AI_REVIEW_TYPE,
        "ai_review_completed": True,
        "final_human_signoff": False,
        "pilot_human_approved": False,
        "data_release_status": (
            DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
        ),
        "analysis_sandbox_ready": analysis_sandbox_ready,
        "modeling_ready": False,
    }
    for key, value in values.items():
        sheet.append([key, value])


def _write_ai_review_artifacts(
    *,
    review_workbook: Path,
    source_workbook: Path,
    output: Path,
    validation: list[dict[str, object]],
    readiness: dict[str, Any],
    stats: dict[str, Any],
    source_unchanged: bool,
    template_unchanged: bool,
    settings: Settings,
) -> dict[str, Path]:
    now = datetime.now(UTC)
    followup_state = _read_json(
        review_workbook.parent / "ai_review_followup_state.json"
    )
    followup_context = _review_unit_context(
        review_workbook,
        str(followup_state.get("review_unit_id") or ""),
    )
    metadata = AIReviewMetadata(
        source_workbook=_relative(source_workbook, settings),
        review_workbook=_relative(review_workbook, settings),
        review_requirements="AquaPU_GPT56_Human_Review_Requirements.md",
        analysis_sandbox_ready=bool(
            readiness["analysis_sandbox_ready"]
        ),
        created_at=now,
        source_checksum=_sha256(source_workbook),
        review_checksum=_sha256(review_workbook),
        followup_completed=bool(followup_state),
        followup_entity_id=(
            str(followup_state.get("entity_id"))
            if followup_state.get("entity_id")
            else None
        ),
        followup_final_status=(
            str(followup_state.get("final_status"))
            if followup_state.get("final_status")
            else None
        ),
    )
    metadata_path = review_workbook.parent / "ai_review_metadata.json"
    metadata_path.write_text(
        metadata.model_dump_json(indent=2),
        encoding="utf-8",
    )
    sync_state = _read_json(
        review_workbook.parent / "ai_review_sync_state.json"
    )
    runs = list(sync_state.get("sync_runs", []))
    first_sync = int(runs[-2]["appended_rows"]) if len(runs) > 1 else 0
    second_sync = int(runs[-1]["appended_rows"]) if runs else -1
    gold_passed, gold_total = _gold_result(settings)
    recommendation = (
        "ai_review_invalid"
        if not readiness["validation_passed"]
        else (
            "needs_ai_review_followup"
            if stats["needs_followup_count"]
            else "ready_for_analysis_sandbox"
        )
    )
    quarantine_row = next(
        (
            row
            for row in validation
            if row["check_code"]
            == "ai_machine_field_changes_quarantined"
        ),
        {},
    )
    quarantine_details = str(quarantine_row.get("details", ""))
    quarantined_changes = int(
        quarantine_details.rsplit("=", maxsplit=1)[-1] or 0
    )
    attestation = {
        "review_type": AI_REVIEW_TYPE,
        "review_model": AI_REVIEW_MODEL,
        "created_at": now.isoformat(),
        "input_review_checksum": _sha256(review_workbook),
        "source_checksum": _sha256(source_workbook),
        "output_checksum": _sha256(output),
        "validation_passed": readiness["validation_passed"],
        "ai_review_gate_passed": readiness["ai_review_gate_passed"],
        "final_human_signoff": False,
        "pilot_human_approved": False,
        "data_release_status": (
            DataReleaseState.EXCLUDED_PENDING_HUMAN_REVIEW.value
        ),
        "analysis_sandbox_ready": readiness["analysis_sandbox_ready"],
        "modeling_ready": False,
        "recommended_status": recommendation,
        "real_api_called": False,
        "literature_reextracted": False,
        "database_written": False,
        "source_workbook_unchanged": source_unchanged,
        "template_workbook_unchanged": template_unchanged,
        "input_formula_controls_rehydrated": True,
        "quarantined_machine_field_changes": quarantined_changes,
        "gold_assertions_passed": gold_passed,
        "gold_assertions_total": gold_total,
        "followup_completed": bool(followup_state),
        "followup_entity_id": followup_state.get("entity_id"),
        "followup_final_status": followup_state.get("final_status"),
        "followup_analysis_eligibility": followup_state.get(
            "analysis_eligibility"
        ),
    }
    attestation_path = settings.evaluation_path(
        "ai_review_attestation.json"
    )
    attestation_path.parent.mkdir(parents=True, exist_ok=True)
    attestation_path.write_text(
        json.dumps(attestation, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path = settings.evaluation_path(
        "ai_review_validation_summary.csv"
    )
    with summary_path.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "priority",
            "total",
            "approved",
            "modified",
            "accepted_with_risk",
            "needs_followup",
            "rejected",
            "blocking_issues",
            "pilot_human_approved",
            "analysis_sandbox_ready",
        ]
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        for priority in ("P0", "P1"):
            writer.writerow(
                {
                    "priority": priority,
                    "total": stats[f"{priority}_total"],
                    "approved": stats[f"{priority}_approved"],
                    "modified": stats[f"{priority}_modified"],
                    "accepted_with_risk": stats[
                        f"{priority}_accepted_with_risk"
                    ],
                    "needs_followup": stats[
                        f"{priority}_needs_followup"
                    ],
                    "rejected": stats[f"{priority}_rejected"],
                    "blocking_issues": stats["blocking_issue_count"],
                    "pilot_human_approved": False,
                    "analysis_sandbox_ready": readiness[
                        "analysis_sandbox_ready"
                    ],
                }
            )
    report_path = settings.evaluation_path(
        "ai_review_validation_report.md"
    )
    validation_failures = [
        str(row["check_code"])
        for row in validation
        if not bool(row["passed"])
    ]
    followup_lines = "\n".join(
        f"- `{item['review_unit_id']}` ({item['priority']}): "
        f"{item['reason']}"
        for item in stats["needs_followup"]
    ) or "- None"
    report_path.write_text(
        "\n".join(
            (
                "# AI Review Validation Report",
                "",
                f"- Input checksum: `{_sha256(review_workbook)}`",
                f"- Output checksum: `{_sha256(output)}`",
                f"- AI review model: `{AI_REVIEW_MODEL}`",
                f"- P0 total/approved/modified: "
                f"{stats['P0_total']}/{stats['P0_approved']}/"
                f"{stats['P0_modified']}",
                f"- P0 needs followup/rejected: "
                f"{stats['P0_needs_followup']}/"
                f"{stats['P0_rejected']}",
                f"- P1 total/approved/modified: "
                f"{stats['P1_total']}/{stats['P1_approved']}/"
                f"{stats['P1_modified']}",
                f"- P1 needs followup/rejected: "
                f"{stats['P1_needs_followup']}/"
                f"{stats['P1_rejected']}",
                f"- Blocking issues: `{stats['blocking_issue_count']}`",
                f"- Modified records: `{stats['modified_count']}`",
                f"- Accepted with risk: "
                f"`{stats['accepted_with_risk_count']}`",
                f"- First sync appended rows: `{first_sync}`",
                f"- Second sync appended rows: `{second_sync}`",
                f"- Apply validate-only: "
                f"`{readiness['status']}`",
                f"- Validation failures: "
                f"`{','.join(validation_failures) or 'none'}`",
                f"- AI-reviewed output: `{_relative(output, settings)}`",
                f"- Source workbook unchanged: `{source_unchanged}`",
                f"- Review template unchanged: `{template_unchanged}`",
                "- Input formula controls rehydrated from canonical "
                "template: `true`",
                f"- Quarantined direct machine-field changes: "
                f"`{quarantined_changes}`",
                f"- Gold assertions: `{gold_passed}/{gold_total}`",
                "- Pilot human approved: `false`",
                "- Data release status: "
                "`excluded_pending_human_review`",
                f"- Analysis sandbox ready: "
                f"`{str(readiness['analysis_sandbox_ready']).lower()}`",
                "- Modeling ready: `false`",
                "- Real API called: `false`",
                "- Literature re-extracted: `false`",
                "- Database written: `false`",
                f"- Recommended status: `{recommendation}`",
                f"- Follow-up entity: "
                f"`{followup_state.get('entity_id', 'none')}`",
                f"- Follow-up final status: "
                f"`{followup_state.get('final_status', 'not_run')}`",
                "",
                "## Needs followup",
                followup_lines,
                "",
                "AI review is independent model review and is not human "
                "approval.",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    followup_report_path = settings.evaluation_path(
        settings.ai_review_followup_report_name
    )
    evidence_lines = "\n".join(
        (
            f"- PDF page index `{item.get('pdf_page_index')}` "
            f"(printed `{item.get('printed_page_label')}`), "
            f"record `{item.get('observation_id')}`: "
            f"{item.get('source_quote')}"
        )
        for item in followup_state.get("evidence", [])
        if isinstance(item, dict)
    ) or "- No resolved evidence packet."
    final_status = str(
        followup_state.get("final_status") or "not_run"
    )
    modified_before = stats["modified_count"]
    if (
        final_status == "modified"
        and followup_state.get("previous_status") != "modified"
    ):
        modified_before -= 1
    resolved = bool(followup_state) and final_status != "needs_followup"
    excluded = (
        followup_state.get("analysis_eligibility") == "excluded"
    )
    followup_report_path.write_text(
        "\n".join(
            (
                "# AI Review Follow-up Report",
                "",
                f"- Document: "
                f"`{followup_state.get('document_id', 'unknown')}`",
                f"- Entity type: "
                f"`{followup_state.get('entity_type', 'unknown')}`",
                f"- Entity ID: "
                f"`{followup_state.get('entity_id', 'unknown')}`",
                f"- Priority: "
                f"`{followup_context.get('priority', 'unknown')}`",
                f"- Severity: "
                f"`{followup_context.get('severity', 'unknown')}`",
                f"- Source pages: "
                f"`{followup_context.get('review_source_pages', 'none')}`",
                f"- Blocks document approval: "
                f"`{str(stats['blocking_issue_count'] > 0).lower()}`",
                f"- Successfully resolved: "
                f"`{str(resolved).lower()}`",
                f"- Final review status: `{final_status}`",
                f"- Excluded from analysis candidate: "
                f"`{str(excluded).lower()}`",
                f"- Change reason: "
                f"{followup_state.get('change_reason', 'not available')}",
                f"- Modified count: `{stats['modified_count']}`",
                f"- Modified count change: "
                f"`{modified_before} -> "
                f"{stats['modified_count']}`",
                f"- Needs followup count: "
                f"`{stats['needs_followup_count']}`",
                f"- Blocking issues: `{stats['blocking_issue_count']}`",
                f"- Gold assertions: `{gold_passed}/{gold_total}`",
                f"- Source workbook unchanged: `{source_unchanged}`",
                f"- Review template unchanged: `{template_unchanged}`",
                "- Real API called: `false`",
                "- Literature re-extracted: `false`",
                f"- Recommended status: `{recommendation}`",
                "",
                "## Evidence used",
                evidence_lines,
                "",
                "## Original review-decision raw_json",
                "```json",
                str(followup_context.get("raw_json") or "{}"),
                "```",
                "",
                "This is an independent AI review decision, not human "
                "approval.",
            )
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "metadata": metadata_path,
        "report": report_path,
        "summary": summary_path,
        "attestation": attestation_path,
        "followup_report": followup_report_path,
    }


def _gold_result(settings: Settings) -> tuple[int, int]:
    path = settings.evaluation_path(
        f"{settings.pilot_report_stem}_report.json"
    )
    payload = _read_json(path)
    acceptance = payload.get("acceptance", {})
    return (
        int(acceptance.get("gold_assertions_passed", 0)),
        int(acceptance.get("gold_assertions_total", 0)),
    )


def _review_unit_context(
    path: Path,
    review_unit_id: str,
) -> dict[str, Any]:
    if not review_unit_id:
        return {}
    workbook = load_workbook(path, read_only=True, data_only=False)
    for row in _sheet_rows(workbook["Core_Review_Units"]):
        if row.get("review_unit_id") == review_unit_id:
            return row
    return {}


def _ensure_ai_log_schema(path: Path) -> None:
    if not path.is_file():
        return
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        current_headers = tuple(reader.fieldnames or ())
        rows = list(reader)
    if current_headers == AI_LOG_HEADERS:
        return
    with TemporaryDirectory(
        dir=path.parent,
        prefix=".ai-log-schema-",
    ) as directory:
        temporary = Path(directory) / path.name
        with temporary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=AI_LOG_HEADERS)
            writer.writeheader()
            writer.writerows(
                {
                    field: row.get(field)
                    for field in AI_LOG_HEADERS
                }
                for row in rows
            )
        temporary.replace(path)


def _decision_hash(row: dict[str, Any]) -> str:
    payload = {
        key: row.get(key)
        for key in (
            "review_unit_id",
            "review_status",
            "reviewed_at",
            "original_value",
            "approved_value",
            "change_reason",
            "evidence_checked",
            "source_page_checked",
        )
    }
    followup = {
        key: row.get(key)
        for key in (
            "review_evidence",
            "review_source_pages",
            "followup_resolution",
        )
        if row.get(key) not in {None, "", False}
    }
    if followup:
        payload["followup"] = followup
    return hashlib.sha256(
        json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        ).encode()
    ).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _relative(path: Path, settings: Settings) -> str:
    try:
        return path.resolve().relative_to(
            settings.project_root
        ).as_posix()
    except ValueError:
        return path.name


def _valid_timestamp(value: Any) -> bool:
    if not value:
        return False
    try:
        datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return False
    return True


def _equivalent(left: Any, right: Any) -> bool:
    if left == right:
        return True
    if left is None or right is None:
        return False
    return str(left).strip() == str(right).strip()


def _excel_json(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
        )
    return value


def _check(
    check_code: str,
    passed: bool,
    details: str = "",
) -> dict[str, object]:
    return {
        "check_code": check_code,
        "passed": passed,
        "details": details or ("passed" if passed else "failed"),
    }
