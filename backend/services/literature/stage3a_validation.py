"""Deterministic Stage 3A candidate validation and identity rules."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from backend.domain.literature_stage3a import (
    CandidateSourceScope,
    CandidateType,
    CandidateValidationStatus,
    ExtractionIssue,
    IssueCode,
    LocalFormulationFact,
    LocalMeasurement,
    LocalProcedureStep,
    LocalSampleMention,
    LocalTestMethod,
    SampleCreationBasis,
)
from backend.domain.literature_v2 import ContextPackScope, TableCandidateType
from backend.domain.pu_literature_fields import (
    PU_FIELD_REGISTRY,
    StorageCategory,
)
from backend.services.literature.stage3a_field_catalog import (
    allowed_field_codes,
    is_value_basis_pseudo_code,
    resolve_formulation_field_selection,
    resolve_procedure_field_selection,
)

_NA_TOKENS = {
    "n/a",
    "na",
    "n.a.",
    "unknown",
    "not reported",
    "not_reported",
    "none",
    "-",
    "—",
    "/",
}
_WHITESPACE = re.compile(r"\s+")
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?")


@dataclass
class EvidenceRecord:
    evidence_id: str
    document_id: str
    text: str
    context_pack_ids: set[str] = field(default_factory=set)
    table_id: str | None = None
    is_table_cell: bool = False
    is_header: bool = False
    row_index: int | None = None
    column_index: int | None = None
    source_scope_hint: CandidateSourceScope | None = None


@dataclass
class ValidationContext:
    document_id: str
    evidence: dict[str, EvidenceRecord]
    pack_scopes: dict[str, ContextPackScope]
    pack_evidence: dict[str, set[str]]
    table_types: dict[str, TableCandidateType]
    stage2_sample_names: set[str]
    adjacent_pack_evidence: dict[str, set[str]]
    pack_table_ids: dict[str, set[str]] = field(default_factory=dict)


def stable_candidate_id(
    *,
    document_id: str,
    candidate_type: CandidateType,
    canonical_field: str | None,
    raw_occurrence: str,
    evidence_ids: list[str],
    context_identity: str | None = None,
) -> str:
    """Deterministic candidate ID.

    Identity inputs:
    - candidate type + canonical field + raw occurrence + sorted evidence IDs
    - optional context_identity (context-pack / local_ref / batch) so overlapping
      extractions with different context cannot collide on the same ID
    """

    payload = {
        "document_id": document_id,
        "candidate_type": candidate_type.value,
        "canonical_field": canonical_field or "",
        "raw_occurrence": raw_occurrence,
        "evidence_ids": sorted(evidence_ids),
        "context_identity": context_identity or "",
    }
    digest = hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()[:16].upper()
    return f"CAND-{candidate_type.value[:4].upper()}-{digest}"


def stable_issue_id(document_id: str, issue_code: IssueCode, seed: str) -> str:
    digest = hashlib.sha256(
        f"{document_id}|{issue_code.value}|{seed}".encode()
    ).hexdigest()[:12].upper()
    return f"ISSUE-{digest}"


def normalize_match_text(value: str) -> str:
    return _WHITESPACE.sub(" ", value).strip().casefold()


def is_na_token(value: object | None) -> bool:
    if value is None:
        return False
    return normalize_match_text(str(value)) in _NA_TOKENS


def evidence_texts(ctx: ValidationContext, evidence_ids: list[str]) -> str:
    return "\n".join(ctx.evidence[eid].text for eid in evidence_ids if eid in ctx.evidence)


def value_supported_by_evidence(value: object | None, evidence_text: str) -> bool:
    if value is None:
        return True
    if is_na_token(value):
        return False
    text = normalize_match_text(evidence_text)
    token = normalize_match_text(str(value))
    if token and token in text.replace(" ", ""):
        return True
    if token and token in text:
        return True
    if _NUMBER.fullmatch(str(value).strip()):
        numbers = {_canonical_number(item) for item in _NUMBER.findall(evidence_text)}
        return _canonical_number(str(value)) in numbers
    return False


def _canonical_number(value: str) -> str:
    try:
        number = float(value)
    except ValueError:
        return value.casefold()
    if number.is_integer():
        return str(int(number))
    return format(number, ".15g")


_FIELD_ALIASES: dict[StorageCategory, dict[str, str]] = {
    StorageCategory.FORMULATION_FACT: {
        "polyol": "formulation.polyol",
        "chain_extender": "formulation.chain_extender",
        "isocyanate": "formulation.diisocyanate_polyisocyanate",
        "diisocyanate": "formulation.diisocyanate_polyisocyanate",
        "polyisocyanate": "formulation.diisocyanate_polyisocyanate",
        "neutralizing_agent": "formulation.neutralizer",
        "neutralizer": "formulation.neutralizer",
        "internal_emulsifier": "formulation.internal_emulsifier",
        "catalyst": "formulation.catalyst",
        "solvent": "formulation.solvent",
        "crosslinker": "formulation.crosslinker",
        "nco_oh_ratio": "formulation.nco_oh_ratio.reported",
    },
    StorageCategory.MEASUREMENT: {
        "tensile_strength": "mechanical.tensile_strength",
        "youngs_modulus": "mechanical.modulus",
        "young_modulus": "mechanical.modulus",
        "modulus": "mechanical.modulus",
        "elongation_at_break": "mechanical.elongation_at_break",
        "peel_strength": "adhesion.peel_strength",
        "t_peel_strength": "adhesion.peel_strength",
        "adhesive_strength": "adhesion.peel_strength",
    },
}


def field_exists(code: str | None, category: StorageCategory | None = None) -> bool:
    if not code:
        return False
    definition = PU_FIELD_REGISTRY.get(code)
    if definition is None:
        return False
    return category is None or definition.storage_category == category


def canonicalize_field_code(
    code: str | None,
    category: StorageCategory | None = None,
) -> str | None:
    """Resolve short/aliased model field codes onto dictionary codes when unique."""

    if not code:
        return None
    if code in PU_FIELD_REGISTRY and (
        category is None or PU_FIELD_REGISTRY[code].storage_category == category
    ):
        return code
    lowered = code.strip().casefold().replace(" ", "_").replace("-", "_")
    if category is not None:
        alias = _FIELD_ALIASES.get(category, {}).get(lowered)
        if alias and alias in PU_FIELD_REGISTRY:
            return alias
        for prefix in (
            "formulation",
            "process",
            "mechanical",
            "adhesion",
            "thermal",
            "surface",
        ):
            candidate = f"{prefix}.{lowered}"
            if candidate in PU_FIELD_REGISTRY and (
                PU_FIELD_REGISTRY[candidate].storage_category == category
            ):
                return candidate
    matches = [
        key
        for key in PU_FIELD_REGISTRY
        if key.rsplit(".", 1)[-1].casefold() == lowered
        and (category is None or PU_FIELD_REGISTRY[key].storage_category == category)
    ]
    if len(matches) == 1:
        return matches[0]
    return code


def validate_sample_mention(
    mention: LocalSampleMention,
    *,
    ctx: ValidationContext,
    context_pack_id: str,
) -> tuple[CandidateValidationStatus, list[IssueCode], list[str]]:
    codes: list[IssueCode] = []
    messages: list[str] = []
    scope = _pack_scope(ctx, context_pack_id)
    if scope == CandidateSourceScope.SECONDARY:
        codes.append(IssueCode.SECONDARY_ONLY_SOURCE_FACT)
        messages.append("Secondary packs cannot create sample candidates alone.")
        return CandidateValidationStatus.DROPPED, codes, messages
    ok, evid_codes, evid_messages = _validate_evidence_ids(
        mention.evidence_ids, ctx=ctx, context_pack_id=context_pack_id
    )
    codes.extend(evid_codes)
    messages.extend(evid_messages)
    if not ok:
        return CandidateValidationStatus.DROPPED, codes, messages
    text = evidence_texts(ctx, mention.evidence_ids)
    code = (mention.sample_code_raw or "").strip()
    if mention.creation_basis == SampleCreationBasis.IMPLICIT_EXECUTED_PRODUCT:
        if code and normalize_match_text(code) not in normalize_match_text(text):
            codes.append(IssueCode.SAMPLE_NAME_UNANCHORED)
            messages.append("Implicit product must not invent an unanchored sample code.")
            return CandidateValidationStatus.DROPPED, codes, messages
        return CandidateValidationStatus.VALIDATED, codes, messages
    if not code:
        codes.append(IssueCode.SAMPLE_NAME_UNANCHORED)
        messages.append("Sample mention lacks an anchored sample code.")
        return CandidateValidationStatus.DROPPED, codes, messages
    if code in ctx.stage2_sample_names and normalize_match_text(code) not in normalize_match_text(
        text
    ):
        codes.append(IssueCode.SAMPLE_FROM_STAGE2_HALLUCINATION)
        messages.append("Sample code appears only as a Stage 2 sample_names hint.")
        return CandidateValidationStatus.DROPPED, codes, messages
    if normalize_match_text(code) not in normalize_match_text(text):
        codes.append(IssueCode.SAMPLE_NAME_UNANCHORED)
        messages.append("Sample code is not present in cited evidence.")
        return CandidateValidationStatus.DROPPED, codes, messages
    if mention.creation_basis == SampleCreationBasis.TABLE_HEADER_SAMPLE and not any(
        ctx.evidence[eid].is_header or ctx.evidence[eid].is_table_cell
        for eid in mention.evidence_ids
        if eid in ctx.evidence
    ):
        codes.append(IssueCode.TABLE_CELL_PROVENANCE_MISSING)
        messages.append("table_header_sample requires table header/cell evidence.")
        return CandidateValidationStatus.DROPPED, codes, messages
    return CandidateValidationStatus.VALIDATED, codes, messages


def validate_formulation_fact(
    fact: LocalFormulationFact,
    *,
    ctx: ValidationContext,
    context_pack_id: str,
    sample_status: CandidateValidationStatus | None,
    exact_fields_only: bool = False,
) -> tuple[CandidateValidationStatus, list[IssueCode], list[str], str | None]:
    """Validate formulation fact.

    Returns (status, issue_codes, messages, disposition_hint).
    """

    codes: list[IssueCode] = []
    messages: list[str] = []
    # Schema may coerce pseudo codes into unmapped_concept before validation.
    model_code_raw = fact.canonical_field_code or fact.unmapped_concept
    if sample_status in {
        CandidateValidationStatus.DROPPED,
        CandidateValidationStatus.QUARANTINED,
        None,
    }:
        codes.append(IssueCode.DEPENDENCY_SAMPLE_DROPPED)
        messages.append("Formulation fact depends on a dropped/missing sample.")
        return CandidateValidationStatus.QUARANTINED, codes, messages, None
    if _pack_scope(ctx, context_pack_id) == CandidateSourceScope.SECONDARY:
        codes.append(IssueCode.SECONDARY_ONLY_SOURCE_FACT)
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            ["Secondary-only formulation fact."],
            "unsupported_non_target_fact",
        )
    ok, evid_codes, evid_messages = _validate_evidence_ids(
        fact.evidence_ids, ctx=ctx, context_pack_id=context_pack_id
    )
    codes.extend(evid_codes)
    messages.extend(evid_messages)
    if not ok:
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            messages,
            "hallucinated_or_evidence_invalid",
        )
    if is_na_token(fact.raw_value):
        codes.append(IssueCode.NA_TOKEN_AS_VALUE)
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            ["N/A token cannot be a fact value."],
            "hallucinated_or_evidence_invalid",
        )
    if fact.missing_reason is None:
        text = evidence_texts(ctx, fact.evidence_ids)
        if fact.raw_value is not None and not value_supported_by_evidence(fact.raw_value, text):
            codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
            return (
                CandidateValidationStatus.DROPPED,
                codes,
                ["Raw value not found in evidence."],
                "hallucinated_or_evidence_invalid",
            )
        if fact.raw_unit and not value_supported_by_evidence(fact.raw_unit, text):
            # Unit strings like "mole ratio" / "mol" may live in headers, not the value cell.
            header_text = evidence_texts(
                ctx,
                [
                    *fact.row_header_evidence_ids,
                    *fact.column_header_evidence_ids,
                ],
            )
            header_path_text = " ".join(fact.header_path)
            unit_corpus = "\n".join(part for part in (text, header_text, header_path_text) if part)
            unit_norm = normalize_match_text(str(fact.raw_unit))
            semantic_units = {
                "mole ratio",
                "molar ratio",
                "mol %",
                "mol%",
                "phr",
                "mol",
                "molar",
                "mole",
                "wt %",
                "wt%",
                "mass %",
                "mass%",
            }
            if unit_norm not in semantic_units and not value_supported_by_evidence(
                fact.raw_unit, unit_corpus
            ):
                codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
                return (
                    CandidateValidationStatus.DROPPED,
                    codes,
                    ["Raw unit not found in evidence."],
                    "hallucinated_or_evidence_invalid",
                )
    resolved_table = resolve_table_id(
        fact.table_id,
        ctx=ctx,
        evidence_ids=[
            *fact.evidence_ids,
            *fact.cell_evidence_ids,
            *fact.row_header_evidence_ids,
            *fact.column_header_evidence_ids,
        ],
    )
    if resolved_table:
        fact.table_id = resolved_table
        fact.cell_evidence_ids = recover_cell_evidence_ids(
            table_id=resolved_table,
            raw_value=fact.raw_value,
            ctx=ctx,
            preferred=fact.cell_evidence_ids,
        )
        table_issue = _validate_table_numeric_provenance(
            table_id=resolved_table,
            cell_evidence_ids=fact.cell_evidence_ids,
            row_header_evidence_ids=fact.row_header_evidence_ids,
            column_header_evidence_ids=fact.column_header_evidence_ids,
            ctx=ctx,
            require_value_cell=fact.raw_value is not None,
        )
        if table_issue:
            codes.append(table_issue)
            return (
                CandidateValidationStatus.DROPPED,
                codes,
                ["Table provenance incomplete."],
                "hallucinated_or_evidence_invalid",
            )

    if exact_fields_only and fact.canonical_field_code is None:
        codes.append(IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED)
        return (
            CandidateValidationStatus.UNMAPPED,
            codes,
            [fact.unmapped_reason or "No exact field for the printed formulation quantity."],
            "evidence_valid_but_unresolved",
        )
    field_code, basis, unmapped_concept, disposition = resolve_formulation_field_selection(
        model_field_code=model_code_raw,
        material_name_raw=fact.material_name_raw,
        header_path=fact.header_path,
        value_basis=fact.value_basis,
        raw_unit=fact.raw_unit,
    )
    if basis is not None:
        fact.value_basis = basis
    allowed = allowed_field_codes(StorageCategory.FORMULATION_FACT)
    if field_code and field_code not in allowed:
        field_code = None
        unmapped_concept = unmapped_concept or model_code_raw
        disposition = "evidence_valid_but_unresolved"
    if is_value_basis_pseudo_code(model_code_raw) and field_code:
        codes.append(IssueCode.VALUE_BASIS_NOT_FIELD_CODE)
        messages.append(
            f"Pseudo field code {model_code_raw!r} treated as value-basis/unit semantics."
        )
    if field_code:
        fact.canonical_field_code = field_code
        fact.unmapped_concept = None
        fact.unmapped_reason = None
        return CandidateValidationStatus.VALIDATED, codes, messages, disposition
    fact.canonical_field_code = None
    fact.unmapped_concept = unmapped_concept or model_code_raw or "unspecified_formulation_concept"
    fact.unmapped_reason = (
        fact.unmapped_reason
        or "Evidence is valid but no safe dictionary field code could be selected."
    )
    codes.append(IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED)
    messages.append(fact.unmapped_reason)
    return (
        CandidateValidationStatus.UNMAPPED,
        codes,
        messages,
        disposition or "evidence_valid_but_unresolved",
    )


def validate_procedure_step(
    step: LocalProcedureStep,
    *,
    ctx: ValidationContext,
    context_pack_id: str,
) -> tuple[CandidateValidationStatus, list[IssueCode], list[str], str | None]:
    codes: list[IssueCode] = []
    messages: list[str] = []
    model_code_raw = step.canonical_field_code
    if _pack_scope(ctx, context_pack_id) == CandidateSourceScope.SECONDARY:
        codes.append(IssueCode.SECONDARY_ONLY_SOURCE_FACT)
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            ["Secondary-only procedure step."],
            "unsupported_non_target_fact",
        )
    ok, evid_codes, evid_messages = _validate_evidence_ids(
        step.evidence_ids, ctx=ctx, context_pack_id=context_pack_id
    )
    codes.extend(evid_codes)
    messages.extend(evid_messages)
    if not ok:
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            messages,
            "hallucinated_or_evidence_invalid",
        )
    field_code, unmapped_concept = resolve_procedure_field_selection(
        model_code_raw or step.unmapped_concept
    )
    if field_code:
        step.canonical_field_code = field_code
        step.unmapped_concept = None
        step.unmapped_reason = None
    elif model_code_raw or unmapped_concept:
        step.canonical_field_code = None
        step.unmapped_concept = unmapped_concept or model_code_raw
        step.unmapped_reason = (
            step.unmapped_reason
            or "Evidence-valid procedure concept lacks a safe field code."
        )
        codes.append(IssueCode.FIELD_DICTIONARY_MAPPING_UNRESOLVED)
        messages.append(step.unmapped_reason)
        return (
            CandidateValidationStatus.UNMAPPED,
            codes,
            messages,
            "evidence_valid_but_unresolved",
        )
    text = evidence_texts(ctx, step.evidence_ids)
    if normalize_match_text(step.action_raw) not in normalize_match_text(text) and not any(
        normalize_match_text(token) in normalize_match_text(text)
        for token in step.action_raw.split()
        if len(token) >= 4
    ):
        codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
        return (
            CandidateValidationStatus.DROPPED,
            codes,
            ["Procedure action not in evidence."],
            "hallucinated_or_evidence_invalid",
        )
    for raw in (step.temperature_raw, step.duration_raw):
        if raw and not value_supported_by_evidence(raw, text):
            codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
            return (
                CandidateValidationStatus.DROPPED,
                codes,
                ["Procedure parameter not in evidence."],
                "hallucinated_or_evidence_invalid",
            )
    return CandidateValidationStatus.VALIDATED, codes, messages, "mapped_existing_field"


def validate_test_method(
    method: LocalTestMethod,
    *,
    ctx: ValidationContext,
    context_pack_id: str,
) -> tuple[CandidateValidationStatus, list[IssueCode], list[str]]:
    codes: list[IssueCode] = []
    messages: list[str] = []
    if _pack_scope(ctx, context_pack_id) == CandidateSourceScope.SECONDARY:
        codes.append(IssueCode.SECONDARY_ONLY_SOURCE_FACT)
        return CandidateValidationStatus.DROPPED, codes, ["Secondary-only test method."]
    ok, evid_codes, evid_messages = _validate_evidence_ids(
        method.evidence_ids, ctx=ctx, context_pack_id=context_pack_id
    )
    codes.extend(evid_codes)
    messages.extend(evid_messages)
    if not ok:
        return CandidateValidationStatus.DROPPED, codes, messages
    if (
        method.canonical_property_code
        and not field_exists(method.canonical_property_code, StorageCategory.MEASUREMENT)
        and method.canonical_property_code not in PU_FIELD_REGISTRY
    ):
        codes.append(IssueCode.UNKNOWN_FIELD_CODE)
        return CandidateValidationStatus.DROPPED, codes, ["Unknown property code."]
    text = evidence_texts(ctx, method.evidence_ids)
    if normalize_match_text(method.property_name_raw) not in normalize_match_text(
        text
    ) and not any(
        normalize_match_text(token) in normalize_match_text(text)
        for token in method.property_name_raw.split()
        if len(token) >= 3
    ):
        codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
        return CandidateValidationStatus.DROPPED, codes, ["Property name not in evidence."]
    return CandidateValidationStatus.VALIDATED, codes, messages


def validate_measurement(
    measurement: LocalMeasurement,
    *,
    ctx: ValidationContext,
    context_pack_id: str,
    sample_status: CandidateValidationStatus | None,
    method_status: CandidateValidationStatus | None,
) -> tuple[CandidateValidationStatus, list[IssueCode], list[str]]:
    codes: list[IssueCode] = []
    messages: list[str] = []
    if _pack_scope(ctx, context_pack_id) == CandidateSourceScope.SECONDARY:
        codes.append(IssueCode.SECONDARY_ONLY_SOURCE_FACT)
        return CandidateValidationStatus.DROPPED, codes, ["Secondary-only measurement rejected."]
    if sample_status != CandidateValidationStatus.VALIDATED:
        codes.append(IssueCode.ORPHAN_MEASUREMENT)
        codes.append(IssueCode.DEPENDENCY_SAMPLE_DROPPED)
        return CandidateValidationStatus.QUARANTINED, codes, [
            "Measurement missing validated sample."
        ]
    if method_status != CandidateValidationStatus.VALIDATED:
        codes.append(IssueCode.ORPHAN_MEASUREMENT)
        codes.append(IssueCode.DEPENDENCY_METHOD_MISSING)
        return CandidateValidationStatus.QUARANTINED, codes, [
            "Measurement missing validated method."
        ]
    ok, evid_codes, evid_messages = _validate_evidence_ids(
        measurement.evidence_ids, ctx=ctx, context_pack_id=context_pack_id
    )
    codes.extend(evid_codes)
    messages.extend(evid_messages)
    if not ok:
        return CandidateValidationStatus.DROPPED, codes, messages
    code = measurement.canonical_property_code
    if code:
        definition = PU_FIELD_REGISTRY.get(code)
        if definition is None:
            codes.append(IssueCode.UNKNOWN_FIELD_CODE)
            return CandidateValidationStatus.DROPPED, codes, ["Unknown measurement property code."]
        if definition.storage_category == StorageCategory.AGGREGATE_STATISTIC:
            codes.append(IssueCode.AGGREGATE_AS_MEASUREMENT)
            return CandidateValidationStatus.DROPPED, codes, [
                "Aggregate statistic cannot be measurement."
            ]
        if definition.storage_category == StorageCategory.MODEL_METADATA:
            codes.append(IssueCode.MODEL_METADATA_AS_MEASUREMENT)
            return CandidateValidationStatus.DROPPED, codes, [
                "Model metadata cannot be measurement."
            ]
        if definition.storage_category == StorageCategory.DERIVED_FEATURE:
            codes.append(IssueCode.DERIVED_FEATURE_FORBIDDEN)
            return CandidateValidationStatus.DROPPED, codes, [
                "Derived feature forbidden in Stage 3A."
            ]
    if is_na_token(measurement.raw_value):
        codes.append(IssueCode.NA_TOKEN_AS_VALUE)
        return CandidateValidationStatus.DROPPED, codes, [
            "N/A token cannot be a measurement value."
        ]
    text = evidence_texts(ctx, measurement.evidence_ids)
    if measurement.missing_reason is None and measurement.raw_value is not None:
        if not value_supported_by_evidence(measurement.raw_value, text):
            codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
            return CandidateValidationStatus.DROPPED, codes, ["Measurement value not in evidence."]
        if measurement.raw_unit and not value_supported_by_evidence(measurement.raw_unit, text):
            codes.append(IssueCode.VALUE_NOT_IN_EVIDENCE)
            return CandidateValidationStatus.DROPPED, codes, ["Measurement unit not in evidence."]
    resolved_table = resolve_table_id(
        measurement.table_id,
        ctx=ctx,
        evidence_ids=[
            *measurement.evidence_ids,
            *measurement.cell_evidence_ids,
            *measurement.row_header_evidence_ids,
            *measurement.column_header_evidence_ids,
        ],
    )
    if resolved_table:
        measurement.table_id = resolved_table
        measurement.cell_evidence_ids = recover_cell_evidence_ids(
            table_id=resolved_table,
            raw_value=measurement.raw_value,
            ctx=ctx,
            preferred=measurement.cell_evidence_ids,
        )
        table_issue = _validate_table_numeric_provenance(
            table_id=resolved_table,
            cell_evidence_ids=measurement.cell_evidence_ids,
            row_header_evidence_ids=measurement.row_header_evidence_ids,
            column_header_evidence_ids=measurement.column_header_evidence_ids,
            ctx=ctx,
            require_value_cell=measurement.raw_value is not None,
        )
        if table_issue:
            codes.append(table_issue)
            return CandidateValidationStatus.DROPPED, codes, [
                "Table measurement provenance incomplete."
            ]
    return CandidateValidationStatus.VALIDATED, codes, messages


def make_issue(
    *,
    document_id: str,
    issue_code: IssueCode,
    message: str,
    candidate_id: str | None = None,
    context_pack_id: str | None = None,
    evidence_ids: list[str] | None = None,
    details: dict[str, Any] | None = None,
    severity: Literal["error", "warning", "info"] = "error",
) -> ExtractionIssue:
    seed = f"{candidate_id or ''}|{context_pack_id or ''}|{message}"
    return ExtractionIssue(
        issue_id=stable_issue_id(document_id, issue_code, seed),
        document_id=document_id,
        issue_code=issue_code,
        severity=severity,
        message=message,
        candidate_id=candidate_id,
        context_pack_id=context_pack_id,
        evidence_ids=evidence_ids or [],
        details=details or {},
    )


def conflict_group_id(document_id: str, sample_key: str, field_code: str) -> str:
    digest = hashlib.sha256(
        f"{document_id}|{sample_key}|{field_code}".encode()
    ).hexdigest()[:12].upper()
    return f"CONF-{digest}"


def _pack_scope(ctx: ValidationContext, context_pack_id: str) -> CandidateSourceScope:
    scope = ctx.pack_scopes.get(context_pack_id, ContextPackScope.PRIMARY)
    if scope == ContextPackScope.SECONDARY:
        return CandidateSourceScope.SECONDARY
    return CandidateSourceScope.PRIMARY


def _validate_evidence_ids(
    evidence_ids: list[str],
    *,
    ctx: ValidationContext,
    context_pack_id: str,
) -> tuple[bool, list[IssueCode], list[str]]:
    codes: list[IssueCode] = []
    messages: list[str] = []
    if not evidence_ids:
        return False, [IssueCode.MISSING_EVIDENCE], ["No evidence_ids provided."]
    allowed = ctx.pack_evidence.get(context_pack_id, set()) | ctx.adjacent_pack_evidence.get(
        context_pack_id, set()
    )
    for evidence_id in evidence_ids:
        record = ctx.evidence.get(evidence_id)
        if record is None:
            codes.append(IssueCode.MISSING_EVIDENCE)
            messages.append(f"Unknown evidence_id {evidence_id}")
            return False, codes, messages
        if record.document_id != ctx.document_id:
            codes.append(IssueCode.EVIDENCE_WRONG_DOCUMENT)
            return False, codes, [f"Evidence {evidence_id} belongs to another document."]
        if evidence_id not in allowed:
            codes.append(IssueCode.EVIDENCE_OUT_OF_SCOPE)
            return False, codes, [f"Evidence {evidence_id} outside pack/table context."]
    return True, codes, messages


def resolve_table_id(
    table_id: str | None,
    *,
    ctx: ValidationContext,
    evidence_ids: list[str],
) -> str | None:
    """Map model-local table labels onto Stage 2 canonical table IDs when possible."""

    if table_id and table_id in ctx.table_types:
        return table_id
    for evidence_id in evidence_ids:
        record = ctx.evidence.get(evidence_id)
        if record and record.table_id and record.table_id in ctx.table_types:
            return record.table_id
    if not table_id:
        return None
    needle = normalize_match_text(table_id).replace(" ", "").replace("_", "").replace("-", "")
    number_match = re.fullmatch(r"(?:table|tbl)(\d+)", needle)
    label = f"table{number_match.group(1)}" if number_match else needle
    caption_matches: list[str] = []
    for candidate_id, table_type in ctx.table_types.items():
        if table_type != TableCandidateType.DATA_TABLE:
            continue
        # Only texts already bound to this Stage 2 table_id (caption/cells).
        # Do not share unbound chunk text across every table — that makes
        # "Table 2" match every data_table and prevents unique resolution.
        texts = [
            normalize_match_text(record.text).replace(" ", "")
            for record in ctx.evidence.values()
            if record.table_id == candidate_id
        ]
        if any(label in text for text in texts):
            caption_matches.append(candidate_id)
    unique = sorted(set(caption_matches))
    if len(unique) == 1:
        return unique[0]
    linked = {
        record.table_id
        for evidence_id in evidence_ids
        if (record := ctx.evidence.get(evidence_id)) is not None and record.table_id
    }
    linked.discard(None)
    if len(linked) == 1:
        return next(iter(linked))
    # Never keep unresolved model-local labels such as "Table 2" / "TBL-1".
    return None


def recover_cell_evidence_ids(
    *,
    table_id: str,
    raw_value: object | None,
    ctx: ValidationContext,
    preferred: list[str] | None = None,
) -> list[str]:
    """Prefer true physical cells; recover by exact raw value when model cited chunk evidence.

    Empty preferred lists stay empty so missing cell provenance remains a hard drop.
    """

    preferred = preferred or []
    # Empty preferred stays empty so missing cell provenance remains a hard drop.
    if not preferred:
        return []
    usable = [
        evidence_id
        for evidence_id in preferred
        if (record := ctx.evidence.get(evidence_id)) is not None
        and record.is_table_cell
        and record.table_id == table_id
    ]
    if usable:
        return usable
    if raw_value is None:
        return preferred
    # Model often cites chunk evidence; recover physical cells by numeric value.
    recovered = [
        evidence_id
        for evidence_id, record in ctx.evidence.items()
        if record.is_table_cell
        and record.table_id == table_id
        and value_supported_by_evidence(raw_value, record.text)
    ]
    return recovered or preferred


def _validate_table_numeric_provenance(
    *,
    table_id: str,
    cell_evidence_ids: list[str],
    row_header_evidence_ids: list[str],
    column_header_evidence_ids: list[str],
    ctx: ValidationContext,
    require_value_cell: bool,
) -> IssueCode | None:
    del row_header_evidence_ids, column_header_evidence_ids
    table_type = ctx.table_types.get(table_id)
    if table_type is None:
        return IssueCode.INVALID_TABLE_SOURCE
    if table_type != TableCandidateType.DATA_TABLE:
        if table_type == TableCandidateType.FIGURE_AXIS:
            return IssueCode.FIGURE_AXIS_SOURCE
        return IssueCode.INVALID_TABLE_SOURCE
    if require_value_cell and not cell_evidence_ids:
        return IssueCode.TABLE_CELL_PROVENANCE_MISSING
    for evidence_id in cell_evidence_ids:
        record = ctx.evidence.get(evidence_id)
        if record is None or not record.is_table_cell or record.table_id != table_id:
            return IssueCode.TABLE_CELL_PROVENANCE_MISSING
    return None
