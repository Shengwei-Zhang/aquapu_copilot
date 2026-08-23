"""Validate and import Stage 4A review workbooks into reviewed packages."""

from __future__ import annotations

import copy
from collections import Counter
from pathlib import Path
from typing import Any

from openpyxl import load_workbook

from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS,
    IMMUTABLE_COLUMNS,
    LITERATURE_REVIEW_DECISIONS_VERSION,
    REVIEW_DECISIONS,
    REVIEWER_COLUMNS,
    ReviewDecisionRecord,
    ReviewDecisionValue,
    ReviewIssue,
)
from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    DataReleaseState,
    DerivedFeature,
    DocumentPackage,
    FormulationFact,
    HumanReviewState,
    Measurement,
    MissingReason,
    ProcedureStep,
    ReviewState,
    Sample,
    SynthesisProcedure,
    TestMethod,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3c_derived import compute_all_derived_features
from backend.services.literature.stage4a_rows import (
    immutable_payload,
    make_review_row_id,
    procedure_steps,
)
from backend.services.literature.stage4a_safety import cell_contains_formula, reject_formula_input
from backend.services.literature.stage4a_workbook import read_manifest

ENTITY_SHEETS = (
    "Samples",
    "Formulation",
    "Procedures",
    "Test_Methods",
    "Measurements",
    "Derived_Features",
)


def _header_map(sheet: Any) -> dict[str, int]:
    return {
        str(cell.value): index
        for index, cell in enumerate(sheet[1], start=1)
        if cell.value is not None
    }


def _cell_value(sheet: Any, row: int, column: int) -> Any:
    return sheet.cell(row=row, column=column).value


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


def expected_entity_index(package: DocumentPackage) -> dict[str, str]:
    """Map review_row_id -> entity_id for all reviewable Stage 3C entities."""

    document_id = package.document.document_id
    mapping: dict[str, str] = {}
    for sample in package.samples:
        rid = make_review_row_id(document_id, "sample", sample.sample_id)
        mapping[rid] = sample.sample_id
    for fact in package.formulation_facts:
        rid = make_review_row_id(document_id, "formulation_fact", fact.fact_id)
        mapping[rid] = fact.fact_id
    for step in procedure_steps(package):
        rid = make_review_row_id(document_id, "procedure_step", step.step_id)
        mapping[rid] = step.step_id
    for method in package.test_methods:
        rid = make_review_row_id(document_id, "test_method", method.test_method_id)
        mapping[rid] = method.test_method_id
    for measurement in package.measurements:
        rid = make_review_row_id(document_id, "measurement", measurement.measurement_id)
        mapping[rid] = measurement.measurement_id
    for feature in package.derived_features:
        rid = make_review_row_id(document_id, "derived_feature", feature.feature_id)
        mapping[rid] = feature.feature_id
    return mapping


def _entity_lookup(package: DocumentPackage) -> dict[tuple[str, str], Any]:
    lookup: dict[tuple[str, str], Any] = {}
    for sample in package.samples:
        lookup[("sample", sample.sample_id)] = sample
    for fact in package.formulation_facts:
        lookup[("formulation_fact", fact.fact_id)] = fact
    for step in procedure_steps(package):
        lookup[("procedure_step", step.step_id)] = step
    for method in package.test_methods:
        lookup[("test_method", method.test_method_id)] = method
    for measurement in package.measurements:
        lookup[("measurement", measurement.measurement_id)] = measurement
    for feature in package.derived_features:
        lookup[("derived_feature", feature.feature_id)] = feature
    return lookup


def read_review_rows(workbook_path: Path) -> list[dict[str, Any]]:
    workbook = load_workbook(workbook_path, data_only=False)
    rows: list[dict[str, Any]] = []
    for sheet_name in ENTITY_SHEETS:
        sheet = workbook[sheet_name]
        headers = _header_map(sheet)
        for row_idx in range(2, sheet.max_row + 1):
            review_row_id = _as_text(_cell_value(sheet, row_idx, headers["review_row_id"]))
            if not review_row_id:
                continue
            payload: dict[str, Any] = {"_sheet": sheet_name, "_row": row_idx}
            for column in ENTITY_SHEET_COLUMNS:
                cell = sheet.cell(row=row_idx, column=headers[column])
                payload[column] = cell.value
                payload[f"_cell_{column}"] = cell
            rows.append(payload)
    return rows


def validate_review_decisions(
    *,
    workbook_path: Path,
    package: DocumentPackage,
    expected_manifest: dict[str, Any],
    stage3c_artifact_hashes: dict[str, str],
) -> tuple[list[ReviewDecisionRecord], list[ReviewIssue]]:
    issues: list[ReviewIssue] = []
    document_id = package.document.document_id
    try:
        manifest = read_manifest(workbook_path)
    except Exception as exc:  # noqa: BLE001 - surface as review issue
        issues.append(
            ReviewIssue(
                issue_id=stable_id("ISSUE", document_id, "manifest"),
                document_id=document_id,
                issue_code="manifest_unreadable",
                message=str(exc),
            )
        )
        return [], issues

    def add_issue(
        code: str,
        message: str,
        row_id: str | None = None,
        entity_id: str | None = None,
    ) -> None:
        issues.append(
            ReviewIssue(
                issue_id=stable_id("ISSUE", document_id, code, row_id or "", message),
                document_id=document_id,
                issue_code=code,
                message=message,
                review_row_id=row_id,
                entity_id=entity_id,
            )
        )

    if manifest.document_id != document_id:
        add_issue("document_id_mismatch", f"{manifest.document_id} != {document_id}")
    if manifest.source_hash != expected_manifest["source_hash"]:
        add_issue("source_hash_mismatch", "workbook source hash does not match Stage 3C")
    if manifest.stage3c_artifact_hashes != stage3c_artifact_hashes:
        add_issue("stage3c_artifact_hash_mismatch", "stale or tampered Stage 3C artifact hashes")
    for key in (
        "field_dictionary_version",
        "locator_version",
        "artifact_contract_version",
        "normalization_version",
        "calculation_version",
        "review_export_version",
    ):
        if getattr(manifest, key) != expected_manifest[key]:
            add_issue("version_mismatch", f"{key} mismatch")

    expected_rows = expected_entity_index(package)
    evidence_ids = {anchor.evidence_id for anchor in package.evidence_anchors}
    sample_ids = {sample.sample_id for sample in package.samples}
    rows = read_review_rows(workbook_path)
    seen_ids: list[str] = []
    decisions: list[ReviewDecisionRecord] = []

    for row in rows:
        review_row_id = _as_text(row["review_row_id"])
        entity_id = _as_text(row["entity_id"])
        entity_type = _as_text(row["entity_type"])
        seen_ids.append(review_row_id)

        for column in IMMUTABLE_COLUMNS:
            cell = row[f"_cell_{column}"]
            if cell_contains_formula(cell):
                add_issue(
                    "immutable_formula_injection",
                    f"immutable column {column} contains formula",
                    review_row_id,
                    entity_id,
                )

        expected_entity = expected_rows.get(review_row_id)
        if expected_entity is None:
            add_issue("unknown_review_row_id", review_row_id, review_row_id, entity_id)
            continue
        if expected_entity != entity_id:
            add_issue(
                "entity_id_mismatch",
                f"{entity_id} != {expected_entity}",
                review_row_id,
                entity_id,
            )

        # Reconstruct expected immutable payload from live Stage 3C package via row id stability.
        # Importer rejects edits by comparing against freshly rebuilt rows from package.
        # The workbook immutable cells must match the fingerprint-backed export snapshot stored
        # in the manifest for the same review_row_id.
        decision_raw = _as_text(row["review_decision"]).lower() or "pending"
        if decision_raw not in REVIEW_DECISIONS:
            add_issue("illegal_decision", decision_raw, review_row_id, entity_id)
            continue

        for column in REVIEWER_COLUMNS:
            cell = row[f"_cell_{column}"]
            if cell_contains_formula(cell):
                add_issue(
                    "formula_injection_rejected",
                    f"reviewer column {column} contains formula",
                    review_row_id,
                    entity_id,
                )
            err = reject_formula_input(row[column], field_name=column)
            if err:
                add_issue(err, str(row[column]), review_row_id, entity_id)

        corrected_value = row["corrected_value"]
        corrected_unit = _as_text(row["corrected_unit"]) or None
        corrected_sample_id = _as_text(row["corrected_sample_id"]) or None
        corrected_field_code = _as_text(row["corrected_field_code"]) or None
        replacement_evidence_ids = _split_ids(row["replacement_evidence_ids"])
        reviewer_comment = _as_text(row["reviewer_comment"]) or None

        value_changed = any(
            [
                corrected_value not in (None, ""),
                corrected_unit,
                corrected_sample_id,
                corrected_field_code,
            ]
        )

        if decision_raw == ReviewDecisionValue.CORRECT.value:
            if not reviewer_comment:
                add_issue(
                    "correct_missing_comment",
                    "correct requires reviewer_comment",
                    review_row_id,
                    entity_id,
                )
            if value_changed and not replacement_evidence_ids:
                add_issue(
                    "correct_missing_replacement_evidence",
                    "value/unit/field/sample corrections require replacement_evidence_ids",
                    review_row_id,
                    entity_id,
                )
        if decision_raw == ReviewDecisionValue.REJECT.value and not reviewer_comment:
            add_issue(
                "reject_missing_reason",
                "reject requires reviewer_comment",
                review_row_id,
                entity_id,
            )

        if corrected_field_code and corrected_field_code not in PU_FIELD_REGISTRY:
            add_issue(
                "unknown_corrected_field_code",
                corrected_field_code,
                review_row_id,
                entity_id,
            )
        if corrected_sample_id and corrected_sample_id not in sample_ids:
            add_issue(
                "unknown_corrected_sample_id",
                corrected_sample_id,
                review_row_id,
                entity_id,
            )
        for evidence_id in replacement_evidence_ids:
            if evidence_id not in evidence_ids:
                add_issue(
                    "unknown_replacement_evidence",
                    evidence_id,
                    review_row_id,
                    entity_id,
                )
        if corrected_value not in (None, "") and _parse_number(corrected_value) is None:
            add_issue(
                "invalid_corrected_value_type",
                str(corrected_value),
                review_row_id,
                entity_id,
            )

        decisions.append(
            ReviewDecisionRecord(
                decision_id=stable_id("DEC", document_id, review_row_id, decision_raw),
                review_row_id=review_row_id,
                document_id=document_id,
                entity_id=entity_id,
                entity_type=entity_type,
                review_decision=ReviewDecisionValue(decision_raw),
                corrected_value=_parse_number(corrected_value)
                if corrected_value not in (None, "")
                else None,
                corrected_unit=corrected_unit,
                corrected_sample_id=corrected_sample_id,
                corrected_field_code=corrected_field_code,
                replacement_evidence_ids=replacement_evidence_ids,
                reviewer_comment=reviewer_comment,
                schema_version=LITERATURE_REVIEW_DECISIONS_VERSION,
            )
        )

    duplicates = [item for item, count in Counter(seen_ids).items() if count > 1]
    for review_row_id in duplicates:
        add_issue("duplicate_review_row_id", review_row_id, review_row_id)

    missing = sorted(set(expected_rows) - set(seen_ids))
    for review_row_id in missing:
        add_issue("missing_review_row_id", review_row_id, review_row_id)

    # Immutable tamper check against freshly built export rows.
    from backend.services.literature.stage4a_rows import (
        build_derived_rows,
        build_formulation_rows,
        build_measurement_rows,
        build_procedure_rows,
        build_sample_rows,
        build_test_method_rows,
    )

    rebuilt = {
        row["review_row_id"]: immutable_payload(row)
        for row in [
            *build_sample_rows(package),
            *build_formulation_rows(package),
            *build_procedure_rows(package),
            *build_test_method_rows(package),
            *build_measurement_rows(package),
            *build_derived_rows(package),
        ]
    }
    for row in rows:
        review_row_id = _as_text(row["review_row_id"])
        expected = rebuilt.get(review_row_id)
        if expected is None:
            continue
        actual = {key: _as_text(row.get(key)) for key in IMMUTABLE_COLUMNS}
        if actual != expected:
            add_issue(
                "immutable_field_modified",
                "reviewer modified locked source columns",
                review_row_id,
                _as_text(row.get("entity_id")),
            )

    error_issues = [item for item in issues if item.severity == "error"]
    if error_issues:
        return decisions, issues
    return decisions, issues


def _apply_correction_to_fact(
    fact: FormulationFact,
    decision: ReviewDecisionRecord,
) -> FormulationFact:
    payload = fact.model_dump(mode="python")
    if decision.corrected_value is not None:
        payload["raw_value"] = decision.corrected_value
        payload["normalized_value"] = decision.corrected_value
    if decision.corrected_unit is not None:
        payload["raw_unit"] = decision.corrected_unit
        payload["normalized_unit"] = decision.corrected_unit
    if decision.corrected_sample_id is not None:
        payload["sample_id"] = decision.corrected_sample_id
    if decision.corrected_field_code is not None:
        payload["canonical_field_code"] = decision.corrected_field_code
    if decision.replacement_evidence_ids:
        payload["evidence_ids"] = decision.replacement_evidence_ids
    payload["review_status"] = (
        HumanReviewState.MODIFIED
        if decision.provenance == "human_reviewer"
        else HumanReviewState.NOT_REVIEWED
    )
    # FormulationFact has the historical human review field only.  AI
    # authority is carried by the append-only decision/audit sidecar.
    return FormulationFact.model_validate(payload)


def _apply_correction_to_measurement(
    measurement: Measurement,
    decision: ReviewDecisionRecord,
) -> Measurement:
    payload = measurement.model_dump(mode="python")
    if decision.corrected_value is not None:
        payload["raw_value"] = decision.corrected_value
        payload["normalized_value"] = decision.corrected_value
    if decision.corrected_unit is not None:
        payload["raw_unit"] = decision.corrected_unit
        payload["normalized_unit"] = decision.corrected_unit
    if decision.corrected_sample_id is not None:
        payload["sample_id"] = decision.corrected_sample_id
    if decision.corrected_field_code is not None:
        payload["canonical_property_code"] = decision.corrected_field_code
    if decision.replacement_evidence_ids:
        payload["evidence_ids"] = decision.replacement_evidence_ids
    payload["human_review_status"] = (
        HumanReviewState.MODIFIED
        if decision.provenance == "human_reviewer"
        else HumanReviewState.NOT_REVIEWED
    )
    if decision.provenance == "ai_final_reviewer":
        payload["review_state"] = ReviewState.MODIFIED
        payload["llm_audit_status"] = "ai_final_corrected"
        payload["review_basis"] = "ai_final_evidence_bound_v1"
    return Measurement.model_validate(payload)


def _mark_formal_release_eligible(entity: Any) -> Any:
    """Mark a human/AI-final reviewed entity as eligible for the formal plane.

    Stage 3C deliberately defaults source entities to ``excluded``.  Once an
    explicit review decision keeps an entity in the reviewed package, retaining
    that upstream status makes the package internally contradictory: the entity
    is formal by membership but excluded by metadata.  This transition changes
    review/release metadata only; it never changes scientific content.
    """

    if hasattr(entity, "data_release_status"):
        entity.data_release_status = DataReleaseState.EDA_READY
    return entity


def build_reviewed_package(
    package: DocumentPackage,
    decisions: list[ReviewDecisionRecord],
    *,
    unresolved_procedure_candidate_ids: set[str] | None = None,
) -> tuple[DocumentPackage, list[str]]:
    """Build a reviewed package; never mutates the Stage 3C source package."""

    decision_map = {item.entity_id: item for item in decisions}
    lookup = _entity_lookup(package)
    stale_ids: list[str] = []

    accepted_samples: list[Sample] = []
    accepted_facts: list[FormulationFact] = []
    accepted_steps: list[ProcedureStep] = []
    accepted_methods: list[TestMethod] = []
    accepted_measurements: list[Measurement] = []

    changed_input_ids: set[str] = set()

    for entity_id, decision in decision_map.items():
        entity_type = decision.entity_type
        entity = lookup.get((entity_type, entity_id))
        if entity is None:
            continue
        if decision.review_decision in {
            ReviewDecisionValue.PENDING,
            ReviewDecisionValue.DEFER,
            ReviewDecisionValue.REJECT,
        }:
            if decision.review_decision == ReviewDecisionValue.REJECT and entity_type in {
                "formulation_fact",
                "procedure_step",
                "measurement",
            }:
                changed_input_ids.add(entity_id)
            continue
        if decision.review_decision == ReviewDecisionValue.ACCEPT:
            if entity_type == "sample":
                sample = copy.deepcopy(entity)
                if decision.provenance == "human_reviewer":
                    sample.human_review_status = HumanReviewState.APPROVED
                else:
                    sample.review_state = ReviewState.APPROVED
                    sample.llm_audit_status = "ai_final_approved"
                    sample.review_basis = "ai_final_evidence_bound_v1"
                accepted_samples.append(_mark_formal_release_eligible(sample))
            elif entity_type == "formulation_fact":
                fact = copy.deepcopy(entity)
                if decision.provenance == "human_reviewer":
                    fact.review_status = HumanReviewState.APPROVED
                accepted_facts.append(_mark_formal_release_eligible(fact))
            elif entity_type == "procedure_step":
                step = copy.deepcopy(entity)
                if decision.provenance == "human_reviewer":
                    step.human_review_status = HumanReviewState.APPROVED
                else:
                    step.review_state = ReviewState.APPROVED
                    step.llm_audit_status = "ai_final_approved"
                    step.review_basis = "ai_final_evidence_bound_v1"
                accepted_steps.append(_mark_formal_release_eligible(step))
            elif entity_type == "test_method":
                method = copy.deepcopy(entity)
                if decision.provenance == "human_reviewer":
                    method.human_review_status = HumanReviewState.APPROVED
                else:
                    method.review_state = ReviewState.APPROVED
                    method.llm_audit_status = "ai_final_approved"
                    method.review_basis = "ai_final_evidence_bound_v1"
                accepted_methods.append(_mark_formal_release_eligible(method))
            elif entity_type == "measurement":
                measurement = copy.deepcopy(entity)
                if decision.provenance == "human_reviewer":
                    measurement.human_review_status = HumanReviewState.APPROVED
                else:
                    measurement.review_state = ReviewState.APPROVED
                    measurement.llm_audit_status = "ai_final_approved"
                    measurement.review_basis = "ai_final_evidence_bound_v1"
                accepted_measurements.append(_mark_formal_release_eligible(measurement))
        elif decision.review_decision == ReviewDecisionValue.CORRECT:
            changed_input_ids.add(entity_id)
            if entity_type == "formulation_fact":
                accepted_facts.append(
                    _mark_formal_release_eligible(
                        _apply_correction_to_fact(entity, decision)
                    )
                )
            elif entity_type == "measurement":
                accepted_measurements.append(
                    _mark_formal_release_eligible(
                        _apply_correction_to_measurement(entity, decision)
                    )
                )
            elif entity_type == "sample":
                sample = copy.deepcopy(entity)
                if decision.corrected_value is not None:
                    sample.sample_code = str(decision.corrected_value)
                    sample.normalized_sample_code = str(decision.corrected_value)
                if decision.provenance == "human_reviewer":
                    sample.human_review_status = HumanReviewState.MODIFIED
                else:
                    sample.review_state = ReviewState.MODIFIED
                    sample.llm_audit_status = "ai_final_corrected"
                    sample.review_basis = "ai_final_evidence_bound_v1"
                accepted_samples.append(_mark_formal_release_eligible(sample))
            elif entity_type == "procedure_step":
                step = copy.deepcopy(entity)
                if decision.corrected_value is not None:
                    step.action = str(decision.corrected_value)
                if decision.provenance == "human_reviewer":
                    step.human_review_status = HumanReviewState.MODIFIED
                else:
                    step.review_state = ReviewState.MODIFIED
                    step.llm_audit_status = "ai_final_corrected"
                    step.review_basis = "ai_final_evidence_bound_v1"
                accepted_steps.append(_mark_formal_release_eligible(step))
            elif entity_type == "test_method":
                method = copy.deepcopy(entity)
                if decision.corrected_value is not None:
                    method.property_name = str(decision.corrected_value)
                if decision.provenance == "human_reviewer":
                    method.human_review_status = HumanReviewState.MODIFIED
                else:
                    method.review_state = ReviewState.MODIFIED
                    method.llm_audit_status = "ai_final_corrected"
                    method.review_basis = "ai_final_evidence_bound_v1"
                accepted_methods.append(_mark_formal_release_eligible(method))

    # Recompute derived features from approved/corrected inputs only.
    recomputed = compute_all_derived_features(
        document_id=package.document.document_id,
        samples=accepted_samples or package.samples,
        facts=accepted_facts,
        steps=accepted_steps,
        unresolved_procedure_candidate_ids=unresolved_procedure_candidate_ids or set(),
    )
    recomputed_by_code = {
        (item.sample_id, item.canonical_field_code): item for item in recomputed
    }

    accepted_derived: list[DerivedFeature] = []
    for feature in package.derived_features:
        maybe_decision = decision_map.get(feature.feature_id)
        if maybe_decision is None or maybe_decision.review_decision not in {
            ReviewDecisionValue.ACCEPT,
            ReviewDecisionValue.CORRECT,
        }:
            continue
        decision = maybe_decision
        input_ids = set(feature.input_fact_ids) | set(feature.input_procedure_step_ids)
        if input_ids & changed_input_ids:
            stale_ids.append(feature.feature_id)
            replacement = recomputed_by_code.get(
                (feature.sample_id, feature.canonical_field_code)
            )
            if replacement is not None:
                accepted_derived.append(replacement)
            else:
                accepted_derived.append(
                    DerivedFeature(
                        feature_id=feature.feature_id,
                        document_id=feature.document_id,
                        sample_id=feature.sample_id,
                        canonical_field_code=feature.canonical_field_code,
                        calculation_status=CalculationStatus.STALE,
                        formula_version=feature.formula_version,
                        missing_reason=MissingReason.AMBIGUOUS,
                        calculation_warnings=["stale_due_to_source_review_change"],
                        input_fact_ids=list(feature.input_fact_ids),
                        input_procedure_step_ids=list(feature.input_procedure_step_ids),
                        review_status=HumanReviewState.NEEDS_FOLLOWUP,
                    )
                )
            continue
        if decision.review_decision == ReviewDecisionValue.ACCEPT:
            item = copy.deepcopy(feature)
            if decision.provenance == "human_reviewer":
                item.review_status = HumanReviewState.APPROVED
            accepted_derived.append(item)
        else:
            # Correct derived: never keep old computed value; recompute or mark stale.
            stale_ids.append(feature.feature_id)
            replacement = recomputed_by_code.get(
                (feature.sample_id, feature.canonical_field_code)
            )
            if replacement is not None:
                accepted_derived.append(replacement)
            else:
                accepted_derived.append(
                    DerivedFeature(
                        feature_id=feature.feature_id,
                        document_id=feature.document_id,
                        sample_id=feature.sample_id,
                        canonical_field_code=feature.canonical_field_code,
                        calculation_status=CalculationStatus.STALE,
                        formula_version=feature.formula_version,
                        missing_reason=MissingReason.AMBIGUOUS,
                        calculation_warnings=["stale_due_to_derived_correction"],
                        review_status=(
                            HumanReviewState.MODIFIED
                            if decision.provenance == "human_reviewer"
                            else HumanReviewState.NOT_REVIEWED
                        ),
                    )
                )

    reviewed = copy.deepcopy(package)
    reviewed.samples = accepted_samples
    reviewed.formulation_facts = accepted_facts
    reviewed.test_methods = accepted_methods
    reviewed.measurements = accepted_measurements
    reviewed.derived_features = accepted_derived
    accepted_sample_ids = {item.sample_id for item in accepted_samples}
    reviewed.experiment_series = [
        _mark_formal_release_eligible(
            series.model_copy(
                update={
                    "sample_ids": [
                        sample_id
                        for sample_id in series.sample_ids
                        if sample_id in accepted_sample_ids
                    ],
                    "review_state": ReviewState.APPROVED,
                    "human_review_status": HumanReviewState.APPROVED,
                }
            )
        )
        for series in package.experiment_series
        if any(sample_id in accepted_sample_ids for sample_id in series.sample_ids)
    ]
    new_procedures: list[SynthesisProcedure] = []
    for procedure in package.procedures:
        cloned = copy.deepcopy(procedure)
        # A reviewed package contains only accepted Samples.  Procedure-level
        # assignments are inherited by steps whose own assignment is empty, so
        # carrying rejected/deferred Sample IDs into the reviewed package would
        # create a formal dependency orphan even when the accepted steps are
        # otherwise valid.  Preserve only assignments that survived review.
        cloned.sample_ids = [
            sample_id
            for sample_id in procedure.sample_ids
            if sample_id in accepted_sample_ids
        ]
        cloned.steps = [
            step for step in accepted_steps if step.procedure_id == procedure.procedure_id
        ]
        if cloned.steps:
            new_procedures.append(cloned)
    reviewed.procedures = new_procedures
    return reviewed, stale_ids
