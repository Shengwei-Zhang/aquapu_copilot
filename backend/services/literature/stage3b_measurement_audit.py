"""Deterministic measurement value/evidence audit for Stage 3B."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from backend.domain.literature_stage3b import (
    MeasurementAuditDisposition,
    MeasurementEvidenceCause,
    UncertaintyType,
)
from backend.services.literature.stage3a_validation import (
    ValidationContext,
    normalize_match_text,
    value_supported_by_evidence,
)

_PLUS_MINUS = r"(?:±|\+/-|＋/?－|\+/?-)"
_NUMBER = r"[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?"
_PM_RE = re.compile(
    rf"^\s*(?P<central>{_NUMBER})\s*{_PLUS_MINUS}\s*(?P<uncertainty>{_NUMBER})\s*$"
)
_RANGE_RE = re.compile(
    rf"^\s*(?P<low>{_NUMBER})\s*(?:–|—|-|~|to)\s*(?P<high>{_NUMBER})\s*$",
    re.IGNORECASE,
)
_INEQUALITY_RE = re.compile(
    rf"^\s*(?P<op>>=|<=|>|<|≥|≤)\s*(?P<value>{_NUMBER})\s*$"
)
_MULTI_VALUE_RE = re.compile(rf"{_NUMBER}")
_FOOTNOTE_RE = re.compile(r"(?:[\u00b9\u00b2\u00b3\u2070-\u2079\*†‡]+|\[[a-z]\])\s*$", re.I)
_NUMBER_FULL = re.compile(rf"^{_NUMBER}$")


@dataclass(frozen=True, slots=True)
class ParsedMeasurementValue:
    raw_value_text: str
    central_value: float | None
    uncertainty: float | None
    uncertainty_type: UncertaintyType
    range_low: float | None = None
    range_high: float | None = None
    inequality_op: str | None = None
    cause: MeasurementEvidenceCause | None = None
    tokens_in_source: list[str] | None = None


@dataclass(frozen=True, slots=True)
class MeasurementAuditResult:
    candidate_id: str
    cause: MeasurementEvidenceCause
    disposition: MeasurementAuditDisposition
    parsed: ParsedMeasurementValue | None
    notes: str
    evidence_ids: list[str]
    matched_source_text: str | None = None


def normalize_typography(text: str) -> str:
    """Deterministic Unicode/whitespace normalization without rewriting digits."""

    value = unicodedata.normalize("NFKC", text)
    value = value.replace("\u00a0", " ").replace("\u2009", " ").replace("\u202f", " ")
    value = value.replace("−", "-").replace("–", "-").replace("—", "-")
    value = value.replace("+/-", "±").replace("+/-", "±")
    value = re.sub(r"[ \t]+", " ", value)
    return value.strip()


def parse_measurement_expression(raw: object | None) -> ParsedMeasurementValue:
    text = "" if raw is None else str(raw).strip()
    raw_text = text
    if not text:
        return ParsedMeasurementValue(
            raw_value_text="",
            central_value=None,
            uncertainty=None,
            uncertainty_type=UncertaintyType.NONE,
            cause=MeasurementEvidenceCause.MODEL_HALLUCINATION,
        )
    cleaned = normalize_typography(text)
    footnote_stripped = _FOOTNOTE_RE.sub("", cleaned).strip()
    footnote = footnote_stripped != cleaned
    working = footnote_stripped or cleaned

    pm = _PM_RE.fullmatch(working)
    if pm:
        return ParsedMeasurementValue(
            raw_value_text=raw_text,
            central_value=float(pm.group("central")),
            uncertainty=float(pm.group("uncertainty")),
            uncertainty_type=UncertaintyType.UNRESOLVED,
            cause=MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS,
            tokens_in_source=[pm.group("central"), pm.group("uncertainty")],
        )
    rng = _RANGE_RE.fullmatch(working)
    if rng:
        return ParsedMeasurementValue(
            raw_value_text=raw_text,
            central_value=None,
            uncertainty=None,
            uncertainty_type=UncertaintyType.NONE,
            range_low=float(rng.group("low")),
            range_high=float(rng.group("high")),
            cause=MeasurementEvidenceCause.RANGE,
            tokens_in_source=[rng.group("low"), rng.group("high")],
        )
    ineq = _INEQUALITY_RE.fullmatch(working)
    if ineq:
        return ParsedMeasurementValue(
            raw_value_text=raw_text,
            central_value=float(ineq.group("value")),
            uncertainty=None,
            uncertainty_type=UncertaintyType.NONE,
            inequality_op=ineq.group("op"),
            cause=MeasurementEvidenceCause.INEQUALITY,
            tokens_in_source=[ineq.group("value")],
        )
    numbers = _MULTI_VALUE_RE.findall(working)
    if len(numbers) > 1:
        return ParsedMeasurementValue(
            raw_value_text=raw_text,
            central_value=None,
            uncertainty=None,
            uncertainty_type=UncertaintyType.NONE,
            cause=(
                MeasurementEvidenceCause.FOOTNOTE_SUPERSCRIPT_CONTAMINATION
                if footnote
                else MeasurementEvidenceCause.MULTIPLE_VALUES_IN_ONE_CELL
            ),
            tokens_in_source=numbers,
        )
    if len(numbers) == 1:
        return ParsedMeasurementValue(
            raw_value_text=raw_text,
            central_value=float(numbers[0]),
            uncertainty=None,
            uncertainty_type=UncertaintyType.NONE,
            cause=(
                MeasurementEvidenceCause.FOOTNOTE_SUPERSCRIPT_CONTAMINATION
                if footnote
                else None
            ),
            tokens_in_source=numbers,
        )
    return ParsedMeasurementValue(
        raw_value_text=raw_text,
        central_value=None,
        uncertainty=None,
        uncertainty_type=UncertaintyType.NONE,
        cause=MeasurementEvidenceCause.MODEL_HALLUCINATION,
    )


def _evidence_corpus(ctx: ValidationContext, evidence_ids: list[str]) -> str:
    parts = []
    for eid in evidence_ids:
        record = ctx.evidence.get(eid)
        if record:
            parts.append(record.text)
    return "\n".join(parts)


def _tokens_locate_in_source(tokens: list[str], source: str) -> bool:
    for token in tokens:
        if value_supported_by_evidence(token, source):
            continue
        if _NUMBER_FULL.fullmatch(token.strip()) and value_supported_by_evidence(
            float(token), source
        ):
            continue
        return False
    return True


def _looks_aggregate(payload: dict[str, Any], source: str) -> bool:
    hay = normalize_match_text(
        " ".join(
            [
                str(payload.get("property_name_raw") or ""),
                str(payload.get("reason") or ""),
                source,
            ]
        )
    )
    markers = (
        "mean of all samples",
        "average across",
        "dataset mean",
        "overall mean",
        "population",
        "across samples",
        "all films",
    )
    return any(marker in hay for marker in markers)


def audit_measurement_candidate(
    *,
    candidate_id: str,
    payload: dict[str, Any],
    evidence_ids: list[str],
    ctx: ValidationContext,
    issue_codes: list[str] | None = None,
) -> MeasurementAuditResult:
    """Audit one measurement candidate; never invent or rewrite digits."""

    del issue_codes  # reserved for future issue-aware branching
    raw = payload.get("raw_value")
    parsed = parse_measurement_expression(raw)
    source = _evidence_corpus(ctx, evidence_ids)
    if not source.strip():
        return MeasurementAuditResult(
            candidate_id=candidate_id,
            cause=MeasurementEvidenceCause.WRONG_EVIDENCE_ANCHOR,
            disposition=MeasurementAuditDisposition.QUARANTINE,
            parsed=parsed,
            notes="No usable evidence text for measurement value.",
            evidence_ids=evidence_ids,
        )
    if _looks_aggregate(payload, source):
        return MeasurementAuditResult(
            candidate_id=candidate_id,
            cause=MeasurementEvidenceCause.AGGREGATE_STATISTIC,
            disposition=MeasurementAuditDisposition.AGGREGATE_STATISTIC,
            parsed=parsed,
            notes="Expression describes a cross-sample/dataset statistic.",
            evidence_ids=evidence_ids,
            matched_source_text=source[:240],
        )

    raw_text = parsed.raw_value_text
    norm_raw = normalize_typography(raw_text)
    norm_source = normalize_typography(source)

    # Exact / typography-normalized full expression match.
    if raw_text and (
        normalize_match_text(raw_text) in normalize_match_text(source)
        or normalize_match_text(norm_raw) in normalize_match_text(norm_source)
    ):
        if parsed.cause == MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS,
                disposition=MeasurementAuditDisposition.PROMOTE_MEASUREMENT,
                parsed=parsed,
                notes="Plus-minus expression located in evidence; uncertainty_type unresolved.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )
        if parsed.cause in {
            MeasurementEvidenceCause.RANGE,
            MeasurementEvidenceCause.INEQUALITY,
            MeasurementEvidenceCause.MULTIPLE_VALUES_IN_ONE_CELL,
        }:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=parsed.cause,
                disposition=MeasurementAuditDisposition.KEEP_UNRESOLVED,
                parsed=parsed,
                notes="Expression found in evidence but not a single scalar measurement.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )
        if parsed.central_value is not None:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=(
                    MeasurementEvidenceCause.UNICODE_WHITESPACE_NORMALIZATION_MISMATCH
                    if norm_raw != raw_text
                    else MeasurementEvidenceCause.EVIDENCE_VALID_AFTER_REPAIR
                ),
                disposition=MeasurementAuditDisposition.PROMOTE_MEASUREMENT,
                parsed=parsed,
                notes="Value expression located after deterministic normalization.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )

    tokens = parsed.tokens_in_source or (
        [str(parsed.central_value)] if parsed.central_value is not None else []
    )
    if tokens and _tokens_locate_in_source(tokens, source):
        if parsed.cause == MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS,
                disposition=MeasurementAuditDisposition.PROMOTE_MEASUREMENT,
                parsed=parsed,
                notes="Central/uncertainty tokens located in evidence.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )
        footnote_or_scalar = parsed.cause in {
            None,
            MeasurementEvidenceCause.FOOTNOTE_SUPERSCRIPT_CONTAMINATION,
        }
        if parsed.central_value is not None and footnote_or_scalar:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=MeasurementEvidenceCause.EVIDENCE_VALID_AFTER_REPAIR,
                disposition=MeasurementAuditDisposition.PROMOTE_MEASUREMENT,
                parsed=parsed,
                notes="Numeric token located in evidence.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )
        if parsed.cause:
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=parsed.cause,
                disposition=MeasurementAuditDisposition.KEEP_UNRESOLVED,
                parsed=parsed,
                notes="Tokens located but expression is non-scalar.",
                evidence_ids=evidence_ids,
                matched_source_text=source[:240],
            )

    # Model value absent from cited evidence.
    plus_minus = (
        parsed.cause == MeasurementEvidenceCause.COMPOUND_EXPRESSION_PLUS_MINUS
    )
    if parsed.central_value is not None or plus_minus:
        # Try recovering alternate cell with same numeric central value.
        recovered = _recover_cell_for_value(ctx, parsed)
        if recovered is not None:
            eid, text = recovered
            return MeasurementAuditResult(
                candidate_id=candidate_id,
                cause=MeasurementEvidenceCause.WRONG_EVIDENCE_ANCHOR,
                disposition=MeasurementAuditDisposition.PROMOTE_MEASUREMENT,
                parsed=parsed,
                notes="Recovered alternate cell evidence containing the numeric tokens.",
                evidence_ids=sorted(set([*evidence_ids, eid])),
                matched_source_text=text[:240],
            )
        return MeasurementAuditResult(
            candidate_id=candidate_id,
            cause=MeasurementEvidenceCause.MODEL_HALLUCINATION,
            disposition=MeasurementAuditDisposition.DROP_HALLUCINATION,
            parsed=parsed,
            notes="Parsed tokens not found in cited or recoverable evidence.",
            evidence_ids=evidence_ids,
        )

    return MeasurementAuditResult(
        candidate_id=candidate_id,
        cause=MeasurementEvidenceCause.EXACT_VALUE_LOCATOR_MISMATCH,
        disposition=MeasurementAuditDisposition.KEEP_UNRESOLVED,
        parsed=parsed,
        notes="Could not classify or locate measurement value.",
        evidence_ids=evidence_ids,
    )


def _recover_cell_for_value(
    ctx: ValidationContext,
    parsed: ParsedMeasurementValue,
) -> tuple[str, str] | None:
    tokens = parsed.tokens_in_source or []
    if parsed.central_value is not None and not tokens:
        tokens = [str(parsed.central_value)]
    if not tokens:
        return None
    for evidence_id, record in ctx.evidence.items():
        if not record.is_table_cell:
            continue
        if _tokens_locate_in_source(tokens, record.text):
            return evidence_id, record.text
    return None


def audit_all_value_not_in_evidence_measurements(
    candidates: list[dict[str, Any]],
    *,
    ctx: ValidationContext,
) -> list[MeasurementAuditResult]:
    results: list[MeasurementAuditResult] = []
    for row in candidates:
        if row.get("candidate_type") != "measurement":
            continue
        issues = [str(code) for code in (row.get("issue_codes") or [])]
        if row.get("validation_status") != "dropped" and "value_not_in_evidence" not in issues:
            continue
        if "value_not_in_evidence" not in issues and row.get("validation_status") != "dropped":
            continue
        if "value_not_in_evidence" not in issues:
            continue
        payload = row.get("raw_payload") or {}
        evidence_ids = list(row.get("evidence_ids") or payload.get("evidence_ids") or [])
        results.append(
            audit_measurement_candidate(
                candidate_id=str(row.get("candidate_id")),
                payload=payload,
                evidence_ids=evidence_ids,
                ctx=ctx,
                issue_codes=issues,
            )
        )
    return results
