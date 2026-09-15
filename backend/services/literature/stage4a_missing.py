"""Missing_Facts registration: validate reviewer-reported omitted source facts."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook

from backend.domain.literature_stage4a import (
    MISSING_FACT_COLUMNS,
    MISSING_FACT_DISPOSITIONS,
    MISSING_FACT_ENTITY_TYPES,
    MissingFactDisposition,
    MissingFactRecord,
    ReviewIssue,
)
from backend.domain.pu_literature_fields import (
    PU_FIELD_DICTIONARY_VERSION,
    PU_FIELD_REGISTRY,
    StorageCategory,
)
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    DataReleaseState,
    DocumentPackage,
    EvidenceAnchor,
    FormulationFact,
    HumanReviewState,
    Measurement,
    NormalizationStatus,
    ProcedureOperation,
    ProcedureStep,
    Sample,
    SynthesisProcedure,
    TestMethod,
    ValueBasis,
)
from backend.services.literature.stage3b_validation import normalize_sample_code, stable_id
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage4a_rows import procedure_steps
from backend.services.literature.stage4a_safety import cell_contains_formula, reject_formula_input

_ENTITY_STORAGE = {
    "sample": StorageCategory.SAMPLE,
    "formulation_fact": StorageCategory.FORMULATION_FACT,
    "procedure_step": StorageCategory.PROCEDURE_STEP,
    "test_method": StorageCategory.TEST_METHOD,
    "measurement": StorageCategory.MEASUREMENT,
}


def _header_map(sheet: Any) -> dict[str, int]:
    return {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value is not None
    }


def _as_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def _split_ids(value: Any) -> list[str]:
    text = _as_text(value)
    if not text:
        return []
    return [part.strip() for part in text.replace(",", ";").split(";") if part.strip()]


def _parse_number(value: Any) -> float | str | None:
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    try:
        return float(text)
    except ValueError:
        return text


def _row_is_empty(payload: dict[str, Any]) -> bool:
    return not any(
        _as_text(payload.get(key))
        for key in MISSING_FACT_COLUMNS
        if key != "missing_fact_id"
    )


def _has_source_locator(payload: dict[str, Any], headers: dict[str, int]) -> bool:
    """True when the row has at least one original-text locator.

    Accepted locators (backward-compatible with existing Missing_Facts columns):
    - page (pdf_page_index / printed_page_label)
    - table_id / cell_ref (table/cell locator)
    - optional printed_page_label / block_locator / line_locator columns if present
    """

    locator_keys = (
        "page",
        "table_id",
        "cell_ref",
        "printed_page_label",
        "block_locator",
        "line_locator",
    )
    return any(key in headers and _as_text(payload.get(key)) for key in locator_keys)


def read_and_validate_missing_facts(
    *,
    workbook_path: Path,
    package: DocumentPackage,
) -> tuple[list[MissingFactRecord], list[ReviewIssue]]:
    """Parse Missing_Facts sheet; return records and validation issues."""

    document_id = package.document.document_id
    issues: list[ReviewIssue] = []
    records: list[MissingFactRecord] = []
    workbook = load_workbook(workbook_path, data_only=False)
    if "Missing_Facts" not in workbook.sheetnames:
        issues.append(
            ReviewIssue(
                issue_id=stable_id("ISSUE", document_id, "missing_facts_sheet"),
                document_id=document_id,
                issue_code="missing_sheet_Missing_Facts",
                message="Missing_Facts sheet is required",
            )
        )
        return [], issues

    sheet = workbook["Missing_Facts"]
    headers = _header_map(sheet)
    # Required base columns; locator/quote columns already in MISSING_FACT_COLUMNS.
    # Optional BC columns (printed_page_label / block_locator / line_locator) are
    # read when present and never require rewriting an existing filled workbook.
    for column in MISSING_FACT_COLUMNS:
        if column not in headers:
            issues.append(
                ReviewIssue(
                    issue_id=stable_id("ISSUE", document_id, "mf_col", column),
                    document_id=document_id,
                    issue_code=f"missing_columns:Missing_Facts:{column}",
                    message=f"Missing_Facts missing column {column}",
                )
            )
            return [], issues

    evidence_ids = {
        anchor.evidence_id
        for anchor in package.evidence_anchors
        if anchor.evidence_id
    }
    seen_ids: list[str] = []
    optional_locator_columns = (
        "printed_page_label",
        "block_locator",
        "line_locator",
    )
    readable_columns = list(MISSING_FACT_COLUMNS) + [
        column for column in optional_locator_columns if column in headers
    ]

    def add_issue(
        code: str,
        message: str,
        *,
        row_id: str | None = None,
        severity: Literal["error", "warning", "info"] = "error",
    ) -> None:
        issues.append(
            ReviewIssue(
                issue_id=stable_id("ISSUE", document_id, code, row_id or "", message),
                document_id=document_id,
                issue_code=code,
                severity=severity,
                message=message,
                review_row_id=row_id,
            )
        )

    for row_idx in range(2, sheet.max_row + 1):
        payload = {
            column: sheet.cell(row=row_idx, column=headers[column]).value
            for column in readable_columns
            if column in headers
        }
        cells = {
            column: sheet.cell(row=row_idx, column=headers[column])
            for column in readable_columns
            if column in headers
        }
        if _row_is_empty(payload):
            continue

        for column in readable_columns:
            if column not in cells:
                continue
            if cell_contains_formula(cells[column]):
                add_issue(
                    "formula_injection_rejected",
                    f"Missing_Facts.{column} contains formula",
                    row_id=f"row-{row_idx}",
                )
            err = reject_formula_input(payload[column], field_name=column)
            if err:
                add_issue(err, str(payload[column]), row_id=f"row-{row_idx}")

        entity_type = _as_text(payload["entity_type"]).lower()
        disposition_raw = _as_text(payload["disposition"]).lower()
        evidence = _split_ids(payload["evidence_ids"])
        field_code = _as_text(payload["canonical_field_code"]) or None
        sample_id = _as_text(payload["sample_id"]) or None
        test_method_id = _as_text(payload["test_method_id"]) or None
        comment = _as_text(payload["reviewer_comment"]) or None
        source_quote = _as_text(payload.get("source_quote")) or None
        raw_value = _parse_number(payload["raw_value"])
        raw_unit = _as_text(payload["raw_unit"]) or None

        missing_fact_id = _as_text(payload["missing_fact_id"])
        if not missing_fact_id:
            missing_fact_id = stable_id(
                "MF",
                document_id,
                entity_type,
                sample_id or "",
                field_code or "",
                str(raw_value or ""),
                str(row_idx),
            )
        seen_ids.append(missing_fact_id)

        if entity_type == "derived_feature":
            add_issue(
                "missing_fact_derived_forbidden",
                "DerivedFeature cannot be added manually; recompute instead",
                row_id=missing_fact_id,
            )
            continue
        if entity_type not in MISSING_FACT_ENTITY_TYPES:
            add_issue(
                "missing_fact_illegal_entity_type",
                entity_type or "<empty>",
                row_id=missing_fact_id,
            )
            continue
        if disposition_raw not in MISSING_FACT_DISPOSITIONS:
            add_issue(
                "missing_fact_illegal_disposition",
                disposition_raw or "<empty>",
                row_id=missing_fact_id,
            )
            continue

        allow_unanchored_report = False
        if not evidence:
            if disposition_raw == MissingFactDisposition.REPORT_MISSING.value:
                has_locator = _has_source_locator(payload, headers)
                if comment and source_quote and has_locator:
                    # document_id/source hash consistency is enforced by workbook
                    # import against the live Stage 3C package / manifest.
                    allow_unanchored_report = True
                else:
                    add_issue(
                        "missing_fact_report_missing_locator_required",
                        (
                            "report_missing without evidence_ids requires "
                            "reviewer_comment, exact source_quote, and a page/"
                            "table/cell/block locator"
                        ),
                        row_id=missing_fact_id,
                    )
                    continue
            else:
                add_issue(
                    "missing_fact_evidence_required",
                    "evidence_ids are required for Missing_Facts rows",
                    row_id=missing_fact_id,
                )
                continue
        for evidence_id in evidence:
            if evidence_id not in evidence_ids:
                add_issue(
                    "missing_fact_unknown_evidence",
                    evidence_id,
                    row_id=missing_fact_id,
                )

        if field_code and field_code not in PU_FIELD_REGISTRY:
            add_issue(
                "missing_fact_unknown_field_code",
                field_code,
                row_id=missing_fact_id,
            )
        elif field_code and entity_type in _ENTITY_STORAGE:
            expected_storage = _ENTITY_STORAGE[entity_type]
            actual = PU_FIELD_REGISTRY[field_code].storage_category
            if actual != expected_storage:
                add_issue(
                    "missing_fact_field_category_mismatch",
                    f"{field_code} is {actual.value}, expected {expected_storage.value}",
                    row_id=missing_fact_id,
                )

        import_status: Literal[
            "recorded",
            "added_to_package",
            "issue_only",
            "deferred",
            "reported_missing_unanchored",
        ] = "recorded"
        eligible = True
        if disposition_raw == MissingFactDisposition.DEFER.value:
            import_status = "deferred"
        elif disposition_raw == MissingFactDisposition.REPORT_MISSING.value:
            if allow_unanchored_report:
                import_status = "reported_missing_unanchored"
                eligible = False
            else:
                import_status = "issue_only"
        elif disposition_raw == MissingFactDisposition.ADD_CANDIDATE.value:
            import_status = "recorded"  # may upgrade to added_to_package later

        records.append(
            MissingFactRecord(
                missing_fact_id=missing_fact_id,
                document_id=document_id,
                entity_type=entity_type,
                sample_id=sample_id,
                test_method_id=test_method_id,
                canonical_field_code=field_code,
                raw_value=raw_value,
                raw_unit=raw_unit,
                evidence_ids=evidence,
                page=_as_text(payload.get("page")) or None,
                table_id=_as_text(payload.get("table_id")) or None,
                cell_ref=_as_text(payload.get("cell_ref")) or None,
                header_path=_as_text(payload.get("header_path")) or None,
                source_quote=source_quote,
                reviewer_comment=comment,
                disposition=MissingFactDisposition(disposition_raw),
                import_status=import_status,
                eligible_for_reviewed_package=eligible,
            )
        )

    for fact_id, count in Counter(seen_ids).items():
        if count > 1:
            add_issue(
                "duplicate_missing_fact_id",
                fact_id,
                row_id=fact_id,
            )
    return records, issues


def _primary_anchor(
    package: DocumentPackage,
    evidence_ids: list[str],
) -> EvidenceAnchor:
    by_id = {
        anchor.evidence_id: anchor
        for anchor in package.evidence_anchors
        if anchor.evidence_id
    }
    for evidence_id in evidence_ids:
        if evidence_id in by_id:
            return copy.deepcopy(by_id[evidence_id])
    raise ValueError("missing evidence anchor")


def apply_missing_fact_candidates(
    reviewed: DocumentPackage,
    source_package: DocumentPackage,
    records: list[MissingFactRecord],
    *,
    unresolved_procedure_candidate_ids: set[str] | None = None,
) -> tuple[DocumentPackage, list[MissingFactRecord], list[ReviewIssue]]:
    """Promote eligible add_candidate rows into the reviewed package."""

    document_id = source_package.document.document_id
    issues: list[ReviewIssue] = []
    updated_records: list[MissingFactRecord] = []
    package = copy.deepcopy(reviewed)

    sample_ids = {sample.sample_id for sample in package.samples}
    # Also allow samples still only in source package when decisions accepted none yet
    # but add_candidate references an existing Stage 3C sample.
    source_sample_ids = {sample.sample_id for sample in source_package.samples}
    method_ids = {method.test_method_id for method in package.test_methods} | {
        method.test_method_id for method in source_package.test_methods
    }

    for record in records:
        if record.disposition != MissingFactDisposition.ADD_CANDIDATE:
            if record.disposition == MissingFactDisposition.REPORT_MISSING:
                if not record.evidence_ids:
                    issues.append(
                        ReviewIssue(
                            issue_id=stable_id(
                                "ISSUE",
                                document_id,
                                "mf_unanchored",
                                record.missing_fact_id,
                            ),
                            document_id=document_id,
                            issue_code="evidence_anchor_creation_required",
                            severity="warning",
                            message=(
                                "report_missing has quote/locator but no "
                                "Evidence_Index anchor; do not create formal "
                                "entities or EvidenceAnchor automatically"
                            ),
                            review_row_id=record.missing_fact_id,
                            details={
                                "entity_type": record.entity_type,
                                "eligible_for_reviewed_package": False,
                                "source_quote": record.source_quote,
                                "page": record.page,
                            },
                        )
                    )
                    updated_records.append(
                        record.model_copy(
                            update={
                                "import_status": "reported_missing_unanchored",
                                "eligible_for_reviewed_package": False,
                            }
                        )
                    )
                else:
                    issues.append(
                        ReviewIssue(
                            issue_id=stable_id(
                                "ISSUE",
                                document_id,
                                "mf_report",
                                record.missing_fact_id,
                            ),
                            document_id=document_id,
                            issue_code="missing_fact_reported",
                            severity="info",
                            message="Reviewer reported an unextracted source fact",
                            review_row_id=record.missing_fact_id,
                            details={
                                "entity_type": record.entity_type,
                                "eligible_for_reviewed_package": False,
                            },
                        )
                    )
                    updated_records.append(
                        record.model_copy(
                            update={
                                "import_status": "issue_only",
                                "eligible_for_reviewed_package": False,
                            }
                        )
                    )
            else:
                updated_records.append(
                    record.model_copy(update={"import_status": "deferred"})
                )
            continue

        # Hard reject DerivedFeature already handled in validation.
        if record.entity_type == "procedure_step" and record.sample_id not in sample_ids:
            # Missing_Facts has no procedure selector. Inheriting the first
            # procedure's samples would invent scope; source-only samples may
            # also have been rejected by the reviewer.
            issues.append(
                ReviewIssue(
                    issue_id=stable_id(
                        "ISSUE", document_id, "mf_proc_deps", record.missing_fact_id
                    ),
                    document_id=document_id,
                    issue_code="missing_fact_procedure_deps",
                    severity="warning",
                    message=(
                        f"Missing_Facts {record.missing_fact_id}: "
                        "Procedure add_candidate requires an explicit sample_id "
                        "present in the reviewed package; retained as a missing "
                        "record until its sample assignment is resolved"
                    ),
                    review_row_id=record.missing_fact_id,
                    details={"sample_id": record.sample_id},
                )
            )
            updated_records.append(
                record.model_copy(
                    update={
                        "import_status": "issue_only",
                        "eligible_for_reviewed_package": False,
                        "created_entity_id": None,
                    }
                )
            )
            continue

        if record.entity_type == "measurement":
            sample_ok = bool(record.sample_id) and (
                record.sample_id in sample_ids or record.sample_id in source_sample_ids
            )
            method_ok = bool(record.test_method_id) and record.test_method_id in method_ids
            if not sample_ok or not method_ok:
                issues.append(
                    ReviewIssue(
                        issue_id=stable_id(
                            "ISSUE", document_id, "mf_meas_deps", record.missing_fact_id
                        ),
                        document_id=document_id,
                        issue_code="missing_fact_measurement_deps",
                        severity="warning",
                        message=(
                            "Measurement add_candidate lacks resolvable "
                            "sample_id/test_method_id; recorded as missing issue only"
                        ),
                        review_row_id=record.missing_fact_id,
                    )
                )
                updated_records.append(
                    record.model_copy(update={"import_status": "issue_only"})
                )
                continue

        if not record.canonical_field_code or record.canonical_field_code not in PU_FIELD_REGISTRY:
            issues.append(
                ReviewIssue(
                    issue_id=stable_id(
                        "ISSUE", document_id, "mf_field", record.missing_fact_id
                    ),
                    document_id=document_id,
                    issue_code="missing_fact_add_requires_field_code",
                    severity="warning",
                    message="add_candidate requires a valid canonical_field_code",
                    review_row_id=record.missing_fact_id,
                )
            )
            updated_records.append(
                record.model_copy(update={"import_status": "issue_only"})
            )
            continue

        try:
            entity_id = _promote_candidate(package, source_package, record)
        except Exception as exc:  # noqa: BLE001
            issues.append(
                ReviewIssue(
                    issue_id=stable_id(
                        "ISSUE", document_id, "mf_promote", record.missing_fact_id
                    ),
                    document_id=document_id,
                    issue_code="missing_fact_promote_failed",
                    severity="warning",
                    message=str(exc),
                    review_row_id=record.missing_fact_id,
                )
            )
            updated_records.append(
                record.model_copy(update={"import_status": "issue_only"})
            )
            continue

        sample_ids = {sample.sample_id for sample in package.samples}
        method_ids = {method.test_method_id for method in package.test_methods} | method_ids
        updated_records.append(
            record.model_copy(
                update={
                    "import_status": "added_to_package",
                    "created_entity_id": entity_id,
                }
            )
        )

    # Always recompute derived features after candidate adds; never accept manual DerivedFeature.
    if any(item.import_status == "added_to_package" for item in updated_records):
        package.derived_features = compute_all_derived_features(
            document_id=document_id,
            samples=package.samples or source_package.samples,
            facts=package.formulation_facts,
            steps=procedure_steps(package),
            unresolved_procedure_candidate_ids=unresolved_procedure_candidate_ids or set(),
        )

    return package, updated_records, issues


def _promote_candidate(
    package: DocumentPackage,
    source_package: DocumentPackage,
    record: MissingFactRecord,
) -> str:
    document_id = package.document.document_id
    evidence = _primary_anchor(source_package, record.evidence_ids)
    field_code = record.canonical_field_code or ""

    if record.entity_type == "sample":
        code = str(record.raw_value or record.sample_id or record.missing_fact_id)
        sample_id = record.sample_id or stable_id("SMP", document_id, code)
        sample = Sample(
            sample_id=sample_id,
            document_id=document_id,
            sample_code=code,
            normalized_sample_code=normalize_sample_code(code),
            creation_basis="exact_sample_code",
            identity_evidence_ids=list(record.evidence_ids),
            evidence=[evidence],
            human_review_status=HumanReviewState.MODIFIED,
            data_release_status=DataReleaseState.EDA_READY,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        package.samples.append(sample)
        return sample_id

    if record.entity_type == "formulation_fact":
        if not record.sample_id:
            raise ValueError("formulation_fact add_candidate requires sample_id")
        known_samples = {sample.sample_id for sample in package.samples} | {
            sample.sample_id for sample in source_package.samples
        }
        if record.sample_id not in known_samples:
            raise ValueError(
                f"formulation_fact sample_id not found: {record.sample_id}"
            )
        fact_id = stable_id("FACT", document_id, record.missing_fact_id)
        fact = FormulationFact(
            fact_id=fact_id,
            document_id=document_id,
            sample_id=record.sample_id,
            canonical_field_code=field_code,
            raw_value=record.raw_value,
            raw_unit=record.raw_unit,
            normalized_value=(
                record.raw_value
                if isinstance(record.raw_value, (int, float))
                else None
            ),
            normalized_unit=record.raw_unit,
            value_basis=ValueBasis.AS_REPORTED,
            evidence_ids=list(record.evidence_ids),
            normalization_status=NormalizationStatus.NOT_REQUESTED,
            review_status=HumanReviewState.MODIFIED,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        package.formulation_facts.append(fact)
        return fact_id

    if record.entity_type == "procedure_step":
        if not package.procedures:
            package.procedures.append(
                SynthesisProcedure(
                    procedure_id=stable_id("PROC", document_id, "missing"),
                    document_id=document_id,
                    name="reviewer_missing_procedure",
                )
            )
        procedure = package.procedures[0]
        step_id = stable_id("STEP", document_id, record.missing_fact_id)
        sequence = len(procedure.steps) + 1
        step = ProcedureStep(
            step_id=step_id,
            procedure_id=procedure.procedure_id,
            sequence=sequence,
            action=str(record.raw_value or "missing_procedure_step"),
            evidence=evidence,
            evidence_ids=list(record.evidence_ids),
            operation=ProcedureOperation.OTHER,
            canonical_field_code=field_code,
            applies_to_sample_ids=[record.sample_id] if record.sample_id else [],
            human_review_status=HumanReviewState.MODIFIED,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        procedure.steps.append(step)
        return step_id

    if record.entity_type == "test_method":
        method_id = record.test_method_id or stable_id(
            "TM", document_id, record.missing_fact_id
        )
        method = TestMethod(
            test_method_id=method_id,
            document_id=document_id,
            property_name=str(record.raw_value or field_code),
            evidence=[evidence],
            evidence_ids=list(record.evidence_ids),
            canonical_property_code=field_code,
            human_review_status=HumanReviewState.MODIFIED,
            data_release_status=DataReleaseState.EDA_READY,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        package.test_methods.append(method)
        return method_id

    if record.entity_type == "measurement":
        assert record.sample_id and record.test_method_id
        measurement_id = stable_id("MEAS", document_id, record.missing_fact_id)
        numeric = record.raw_value if isinstance(record.raw_value, (int, float)) else None
        measurement = Measurement(
            measurement_id=measurement_id,
            document_id=document_id,
            sample_id=record.sample_id,
            test_method_id=record.test_method_id,
            property_name=field_code,
            raw_value=record.raw_value,
            raw_unit=record.raw_unit,
            normalized_value=float(numeric) if numeric is not None else None,
            normalized_unit=record.raw_unit,
            measurement_scope="sample",
            evidence=evidence,
            evidence_ids=list(record.evidence_ids),
            canonical_property_code=field_code,
            normalization_status=NormalizationStatus.NOT_REQUESTED,
            human_review_status=HumanReviewState.MODIFIED,
            data_release_status=DataReleaseState.EDA_READY,
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        package.measurements.append(measurement)
        return measurement_id

    raise ValueError(f"unsupported missing fact entity_type: {record.entity_type}")
