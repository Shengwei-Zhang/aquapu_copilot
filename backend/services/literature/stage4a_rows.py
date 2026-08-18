"""Build Stage 4A review workbook rows from Stage 3C artifacts."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from backend.domain.literature_stage4a import (
    ENTITY_SHEET_COLUMNS,
    IMMUTABLE_COLUMNS,
    REVIEWER_COLUMNS,
    ReviewDecisionValue,
    ReviewEntityType,
)
from backend.domain.pu_literature_fields import PU_FIELD_REGISTRY
from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    EvidenceAnchor,
    ProcedureStep,
)
from backend.services.literature.stage3b_validation import stable_id


def _join(values: Iterable[Any] | None) -> str:
    if not values:
        return ""
    return ";".join(str(item) for item in values if item is not None and str(item) != "")


def _scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _locator_fields(anchor: EvidenceAnchor | None) -> dict[str, str]:
    if anchor is None:
        return {
            "source_quote": "",
            "page": "",
            "table_id": "",
            "cell_ref": "",
            "header_path": "",
        }
    locator = anchor.canonical_locator
    page = ""
    if locator is not None and locator.pdf_page_index is not None:
        page = str(locator.pdf_page_index)
    elif anchor.pdf_page_index is not None:
        page = str(anchor.pdf_page_index)
    table_id = ""
    cell_ref = ""
    header_path = ""
    if locator is not None:
        table_id = locator.source_table_id or ""
        if locator.table_row_index is not None or locator.table_column_index is not None:
            cell_ref = (
                f"r{locator.table_row_index if locator.table_row_index is not None else '?'}"
                f"c{locator.table_column_index if locator.table_column_index is not None else '?'}"
            )
        headers = [str(item) for item in (locator.table_header_path or [])]
        header_path = " > ".join(headers)
    return {
        "source_quote": anchor.source_quote or "",
        "page": page,
        "table_id": table_id,
        "cell_ref": cell_ref,
        "header_path": header_path,
    }


def _anchor_map(package: DocumentPackage) -> dict[str, EvidenceAnchor]:
    return {
        evidence_id: anchor
        for anchor in package.evidence_anchors
        if (evidence_id := anchor.evidence_id)
    }


def _primary_anchor(
    evidence_ids: list[str],
    anchors: Mapping[str, EvidenceAnchor],
) -> EvidenceAnchor | None:
    for evidence_id in evidence_ids:
        if evidence_id in anchors:
            return anchors[evidence_id]
    return None


def make_review_row_id(document_id: str, entity_type: str, entity_id: str) -> str:
    return stable_id("RR", document_id, entity_type, entity_id)


def empty_reviewer_fields() -> dict[str, str]:
    return {
        "review_decision": ReviewDecisionValue.PENDING.value,
        "corrected_value": "",
        "corrected_unit": "",
        "corrected_sample_id": "",
        "corrected_field_code": "",
        "replacement_evidence_ids": "",
        "reviewer_comment": "",
    }


def _base_row(
    *,
    document_id: str,
    entity_type: str,
    entity_id: str,
    sample_id: str = "",
    canonical_field_code: str = "",
    raw_value: Any = "",
    raw_unit: str | None = "",
    normalized_value: Any = "",
    normalized_unit: str | None = "",
    fact_origin: str = "",
    evidence_ids: list[str] | None = None,
    anchors: Mapping[str, EvidenceAnchor] | None = None,
    validation_status: str = "",
    normalization_status: str = "",
    calculation_status: str = "",
    issue_codes: str = "",
    formula_rule_version: str = "",
) -> dict[str, str]:
    evidence_ids = evidence_ids or []
    locator = _locator_fields(
        _primary_anchor(evidence_ids, anchors or {})
    )
    row = {
        "review_row_id": make_review_row_id(document_id, entity_type, entity_id),
        "entity_id": entity_id,
        "entity_type": entity_type,
        "sample_id": sample_id or "",
        "canonical_field_code": canonical_field_code or "",
        "raw_value": _scalar(raw_value),
        "raw_unit": raw_unit or "",
        "normalized_value": _scalar(normalized_value),
        "normalized_unit": normalized_unit or "",
        "fact_origin": fact_origin or "",
        "evidence_ids": _join(evidence_ids),
        **locator,
        "validation_status": validation_status or "",
        "normalization_status": normalization_status or "",
        "calculation_status": calculation_status or "",
        "issue_codes": issue_codes or "",
        "formula_rule_version": formula_rule_version or "",
        **empty_reviewer_fields(),
    }
    return {key: row.get(key, "") for key in ENTITY_SHEET_COLUMNS}


def procedure_steps(package: DocumentPackage) -> list[ProcedureStep]:
    steps: list[ProcedureStep] = []
    for procedure in package.procedures:
        steps.extend(procedure.steps)
    return steps


def build_sample_rows(package: DocumentPackage) -> list[dict[str, str]]:
    anchors = _anchor_map(package)
    rows: list[dict[str, str]] = []
    for sample in package.samples:
        evidence_ids = list(sample.identity_evidence_ids or [])
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.SAMPLE.value,
                entity_id=sample.sample_id,
                sample_id=sample.sample_id,
                canonical_field_code="sample.identity",
                raw_value=sample.sample_code,
                normalized_value=sample.normalized_sample_code or sample.sample_code,
                fact_origin="source",
                evidence_ids=evidence_ids,
                anchors=anchors,
                validation_status=str(sample.inheritance_status or ""),
                issue_codes=_join(
                    [
                        sample.relation_type.value if sample.relation_type else "",
                        sample.sample_role.value if sample.sample_role else "",
                    ]
                ),
            )
        )
    return rows


def build_formulation_rows(package: DocumentPackage) -> list[dict[str, str]]:
    anchors = _anchor_map(package)
    rows: list[dict[str, str]] = []
    for fact in package.formulation_facts:
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.FORMULATION_FACT.value,
                entity_id=fact.fact_id,
                sample_id=fact.sample_id,
                canonical_field_code=fact.canonical_field_code or "",
                raw_value=fact.raw_value,
                raw_unit=fact.raw_unit,
                normalized_value=fact.normalized_value,
                normalized_unit=fact.normalized_unit,
                fact_origin=str(fact.fact_origin.value if fact.fact_origin else "source"),
                evidence_ids=list(fact.evidence_ids or []),
                anchors=anchors,
                normalization_status=str(
                    fact.normalization_status.value if fact.normalization_status else ""
                ),
                issue_codes=fact.material_name_raw or "",
                formula_rule_version=str(fact.value_basis.value if fact.value_basis else ""),
            )
        )
    return rows


def build_procedure_rows(package: DocumentPackage) -> list[dict[str, str]]:
    anchors = _anchor_map(package)
    rows: list[dict[str, str]] = []
    for step in procedure_steps(package):
        sample_id = ""
        if step.applies_to_sample_ids:
            sample_id = step.applies_to_sample_ids[0]
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.PROCEDURE_STEP.value,
                entity_id=step.step_id,
                sample_id=sample_id,
                canonical_field_code=step.canonical_field_code or "",
                raw_value=step.action
                or (step.operation.value if step.operation else ""),
                raw_unit="",
                normalized_value=step.action or "",
                fact_origin="source",
                evidence_ids=list(step.evidence_ids or []),
                anchors=anchors,
                validation_status=f"sequence={step.sequence}",
                issue_codes=_join(
                    [
                        f"T={step.temperature_c}" if step.temperature_c is not None else "",
                        f"t={step.duration_min}" if step.duration_min is not None else "",
                    ]
                ),
            )
        )
    return rows


def build_test_method_rows(package: DocumentPackage) -> list[dict[str, str]]:
    anchors = _anchor_map(package)
    rows: list[dict[str, str]] = []
    for method in package.test_methods:
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.TEST_METHOD.value,
                entity_id=method.test_method_id,
                canonical_field_code=method.canonical_property_code or "test.method",
                raw_value=method.property_name or method.instrument or "",
                normalized_value=method.standard_normalized or method.standard or "",
                fact_origin="source",
                evidence_ids=list(method.evidence_ids or []),
                anchors=anchors,
                validation_status=method.standard or "",
            )
        )
    return rows


def build_measurement_rows(package: DocumentPackage) -> list[dict[str, str]]:
    anchors = _anchor_map(package)
    rows: list[dict[str, str]] = []
    for measurement in package.measurements:
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.MEASUREMENT.value,
                entity_id=measurement.measurement_id,
                sample_id=measurement.sample_id or "",
                canonical_field_code=measurement.canonical_property_code or "",
                raw_value=measurement.raw_value,
                raw_unit=measurement.raw_unit,
                normalized_value=measurement.normalized_value,
                normalized_unit=measurement.normalized_unit,
                fact_origin=str(
                    measurement.fact_origin.value if measurement.fact_origin else "source"
                ),
                evidence_ids=list(measurement.evidence_ids or []),
                anchors=anchors,
                validation_status=str(
                    measurement.machine_validation_status
                    or measurement.deterministic_validation_status
                    or ""
                ),
                normalization_status=str(
                    measurement.normalization_status.value
                    if measurement.normalization_status
                    else ""
                ),
                issue_codes=_join(
                    [
                        f"uncertainty={measurement.uncertainty}"
                        if measurement.uncertainty is not None
                        else "",
                        f"method={measurement.test_method_id}"
                        if measurement.test_method_id
                        else "",
                    ]
                ),
            )
        )
    return rows


def build_derived_rows(package: DocumentPackage) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for feature in package.derived_features:
        rows.append(
            _base_row(
                document_id=package.document.document_id,
                entity_type=ReviewEntityType.DERIVED_FEATURE.value,
                entity_id=feature.feature_id,
                sample_id=feature.sample_id,
                canonical_field_code=feature.canonical_field_code,
                raw_value="",
                normalized_value=feature.normalized_value,
                normalized_unit=feature.normalized_unit,
                fact_origin="derived",
                evidence_ids=[],
                calculation_status=str(feature.calculation_status.value),
                issue_codes=_join(
                    [
                        feature.missing_reason.value if feature.missing_reason else "",
                        *feature.calculation_warnings,
                        f"inputs={_join(feature.input_fact_ids)}",
                        f"steps={_join(feature.input_procedure_step_ids)}",
                    ]
                ),
                formula_rule_version=feature.formula_version,
            )
        )
    return rows


def build_unresolved_quarantined_rows(
    *,
    document_id: str,
    slash_dispositions: list[dict[str, Any]],
    unresolved_resolutions: list[dict[str, Any]],
    anchors: Mapping[str, EvidenceAnchor] | None = None,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in slash_dispositions:
        if item.get("status") != "quarantined":
            continue
        entity_id = str(item.get("candidate_id") or item.get("disposition_id"))
        rows.append(
            _base_row(
                document_id=document_id,
                entity_type=ReviewEntityType.QUARANTINED.value,
                entity_id=entity_id,
                sample_id=str(item.get("sample_id") or ""),
                canonical_field_code="formulation.quarantined_slash",
                raw_value=item.get("raw_value_text") or item.get("material_name_raw") or "",
                fact_origin="quarantined",
                evidence_ids=list(item.get("evidence_ids") or []),
                anchors=anchors or {},
                validation_status=str(item.get("classification") or ""),
                issue_codes=str(item.get("reason") or "quarantined"),
            )
        )
    for item in unresolved_resolutions:
        if item.get("status") != "unresolved":
            continue
        entity_id = str(item.get("candidate_id") or item.get("resolution_id"))
        rows.append(
            _base_row(
                document_id=document_id,
                entity_type=ReviewEntityType.UNRESOLVED.value,
                entity_id=entity_id,
                sample_id=str(item.get("sample_id") or ""),
                canonical_field_code=str(item.get("canonical_field_code") or ""),
                raw_value=item.get("raw_value") or item.get("raw_text") or "",
                fact_origin="unresolved",
                evidence_ids=list(item.get("evidence_ids") or []),
                anchors=anchors or {},
                validation_status=str(item.get("disposition") or "unresolved"),
                issue_codes=str(item.get("reason") or item.get("notes") or "unresolved"),
            )
        )
    return rows


def build_evidence_index_rows(package: DocumentPackage) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for anchor in package.evidence_anchors:
        locator = _locator_fields(anchor)
        parse_method = ""
        if anchor.canonical_locator and anchor.canonical_locator.parse_method:
            parse_method = anchor.canonical_locator.parse_method
        else:
            parse_method = anchor.evidence_method or ""
        rows.append(
            {
                "evidence_id": anchor.evidence_id or "",
                "document_id": package.document.document_id,
                "page": locator["page"],
                "table_id": locator["table_id"],
                "cell_ref": locator["cell_ref"],
                "header_path": locator["header_path"],
                "source_quote": locator["source_quote"],
                "locator_type": (
                    anchor.canonical_locator.locator_type.value
                    if anchor.canonical_locator
                    else ""
                ),
                "parse_method": parse_method,
            }
        )
    return rows


def build_field_dictionary_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for code, definition in sorted(PU_FIELD_REGISTRY.items()):
        rows.append(
            {
                "canonical_field_code": code,
                "storage_category": definition.storage_category.value,
                "value_type": definition.value_type.value,
                "label_en": definition.label_en,
                "label_zh": definition.label_zh,
            }
        )
    return rows


def build_document_rows(
    package: DocumentPackage,
    *,
    relative_source_path: str | None,
    source_hash: str,
    versions: Mapping[str, str],
) -> list[dict[str, str]]:
    document = package.document
    return [
        {
            "document_id": document.document_id,
            "title": document.title or "",
            "source_hash": source_hash,
            "relative_source_path": relative_source_path or "",
            "schema_version": versions.get("schema_version", ""),
            "field_dictionary_version": versions.get("field_dictionary_version", ""),
            "locator_version": versions.get("locator_version", ""),
            "artifact_contract_version": versions.get("artifact_contract_version", ""),
            "normalization_version": versions.get("normalization_version", ""),
            "calculation_version": versions.get("calculation_version", ""),
            "stage3c_artifact_version": versions.get("stage3c_artifact_version", ""),
            "patent_inheritance_status": versions.get(
                "patent_inheritance_status",
                "patent_inheritance_real_pilot_pending",
            ),
        }
    ]


def build_summary_rows(summary: Mapping[str, Any]) -> list[dict[str, str]]:
    preferred = [
        "samples",
        "formulation_facts",
        "procedure_steps",
        "test_methods",
        "measurements",
        "derived_features",
        "computed_derived",
        "not_computable",
        "unresolved_procedure",
        "quarantined_formulation",
        "patent_inheritance_real_pilot_pending",
        "provider_calls",
    ]
    rows: list[dict[str, str]] = []
    for key in preferred:
        if key in summary:
            rows.append({"metric": key, "value": _scalar(summary[key])})
    for key, value in summary.items():
        if key not in preferred:
            rows.append({"metric": key, "value": _scalar(value)})
    return rows


def immutable_payload(row: Mapping[str, Any]) -> dict[str, str]:
    # Match the importer's text normalization. Excel/openpyxl round-trips
    # trailing newlines, while review validation intentionally ignores
    # surrounding whitespace via ``_as_text``.
    return {
        key: str(row.get(key, "") or "").strip()
        for key in IMMUTABLE_COLUMNS
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def collect_summary_counts(
    package: DocumentPackage,
    *,
    slash_dispositions: list[dict[str, Any]],
    unresolved_resolutions: list[dict[str, Any]],
    patent_inheritance_status: str,
) -> dict[str, int | str | bool]:
    derived = package.derived_features
    computed = sum(1 for item in derived if item.calculation_status.value == "computed")
    not_computable = sum(
        1 for item in derived if item.calculation_status.value == "not_computable"
    )
    quarantined = sum(1 for item in slash_dispositions if item.get("status") == "quarantined")
    unresolved = sum(1 for item in unresolved_resolutions if item.get("status") == "unresolved")
    return {
        "samples": len(package.samples),
        "formulation_facts": len(package.formulation_facts),
        "procedure_steps": len(procedure_steps(package)),
        "test_methods": len(package.test_methods),
        "measurements": len(package.measurements),
        "derived_features": len(derived),
        "computed_derived": computed,
        "not_computable": not_computable,
        "unresolved_procedure": unresolved,
        "quarantined_formulation": quarantined,
        "patent_inheritance_real_pilot_pending": (
            patent_inheritance_status == "patent_inheritance_real_pilot_pending"
        ),
        "provider_calls": 0,
        "evidence_anchors": len(package.evidence_anchors),
    }


# Re-export reviewer column tuple for workbook writer convenience.
__all__ = [
    "ENTITY_SHEET_COLUMNS",
    "IMMUTABLE_COLUMNS",
    "REVIEWER_COLUMNS",
    "build_derived_rows",
    "build_document_rows",
    "build_evidence_index_rows",
    "build_field_dictionary_rows",
    "build_formulation_rows",
    "build_measurement_rows",
    "build_procedure_rows",
    "build_sample_rows",
    "build_summary_rows",
    "build_test_method_rows",
    "build_unresolved_quarantined_rows",
    "collect_summary_counts",
    "immutable_payload",
    "load_jsonl",
    "make_review_row_id",
    "procedure_steps",
]
