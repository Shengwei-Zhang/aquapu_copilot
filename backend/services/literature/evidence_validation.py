"""Deterministic validation for canonical Literature V2 evidence anchors."""

from __future__ import annotations

import re
from collections.abc import Iterable
from enum import StrEnum

from pydantic import BaseModel, Field

from backend.domain.extraction_schemas import (
    EvidenceValidationResult as LegacyEvidenceValidationResult,
)
from backend.domain.extraction_schemas import ExtractedField, ExtractionStatus
from backend.domain.literature_v2 import ParsedDocumentArtifact, SourceTable
from backend.domain.unified_extraction_schemas import (
    EvidenceAnchor,
    EvidenceLocatorType,
    EvidenceSourceClassification,
)
from backend.services.literature.artifacts import PageArtifact, TableArtifact
from backend.services.literature.text_normalization import normalize_text

EVIDENCE_MATCH_VERSION = "evidence-match-v1.0"
OCR_REVIEW_THRESHOLD = 0.90
WHITESPACE = re.compile(r"\s+")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


class EvidenceValidationStatus(StrEnum):
    VALID = "valid"
    MISSING_LOCATOR = "missing_locator"
    QUOTE_MISMATCH = "quote_mismatch"
    VALUE_NOT_SUPPORTED = "value_not_supported"
    UNIT_NOT_SUPPORTED = "unit_not_supported"
    SAMPLE_MISMATCH = "sample_mismatch"
    METHOD_MISMATCH = "method_mismatch"
    TABLE_HEADER_UNRESOLVED = "table_header_unresolved"
    SECONDARY_SOURCE_ONLY = "secondary_source_only"
    CLAIMS_ONLY = "claims_only"
    OCR_REVIEW_REQUIRED = "ocr_review_required"


class EvidenceMatchBasis(StrEnum):
    RAW_EXACT = "raw_exact"
    CLEANED_EXACT = "cleaned_exact"
    NOT_MATCHED = "not_matched"


class EvidenceMatchLog(BaseModel):
    evidence_id: str
    match_version: str = EVIDENCE_MATCH_VERSION
    basis: EvidenceMatchBasis
    source_object_ids: list[str] = Field(default_factory=list)
    normalization_version: str | None = None
    correction_types: list[str] = Field(default_factory=list)
    fuzzy_matching_used: bool = False


class EvidenceValidationResult(BaseModel):
    evidence_id: str
    status: EvidenceValidationStatus
    source_object_ids: list[str] = Field(default_factory=list)
    match_log: EvidenceMatchLog
    message: str


def validate_evidence_anchor(
    anchor: EvidenceAnchor,
    artifact: ParsedDocumentArtifact,
    *,
    expected_value: float | str | None = None,
    expected_unit: str | None = None,
    expected_sample_terms: list[str] | None = None,
    expected_method_terms: list[str] | None = None,
) -> EvidenceValidationResult:
    """Validate one anchor without fuzzy matching or source mutation."""

    evidence_id = anchor.evidence_id or "<missing-evidence-id>"
    locator = anchor.canonical_locator
    if locator is None or anchor.document_id != artifact.source_document.document_id:
        return _result(
            evidence_id,
            EvidenceValidationStatus.MISSING_LOCATOR,
            [],
            EvidenceMatchBasis.NOT_MATCHED,
            "Canonical locator is missing or references another document.",
        )
    located = _locate_text(anchor, artifact)
    if located is None:
        return _result(
            evidence_id,
            EvidenceValidationStatus.MISSING_LOCATOR,
            [],
            EvidenceMatchBasis.NOT_MATCHED,
            "Referenced page, block, table, or cell does not exist.",
        )
    raw_text, cleaned_text, source_ids, table = located
    if anchor.evidence_source == EvidenceSourceClassification.PATENT_CLAIM:
        return _result(
            evidence_id,
            EvidenceValidationStatus.CLAIMS_ONLY,
            source_ids,
            EvidenceMatchBasis.NOT_MATCHED,
            "Patent claims cannot evidence an executed experiment.",
        )
    if anchor.evidence_source in {
        EvidenceSourceClassification.ABSTRACT,
        EvidenceSourceClassification.CONCLUSION,
        EvidenceSourceClassification.REFERENCE,
        EvidenceSourceClassification.MODEL_GENERATED_SUMMARY,
    }:
        return _result(
            evidence_id,
            EvidenceValidationStatus.SECONDARY_SOURCE_ONLY,
            source_ids,
            EvidenceMatchBasis.NOT_MATCHED,
            "Abstract/conclusion evidence is a secondary mention only.",
        )
    if locator.table_header_path and not _header_path_supported(
        locator.table_header_path,
        table,
    ):
        return _result(
            evidence_id,
            EvidenceValidationStatus.TABLE_HEADER_UNRESOLVED,
            source_ids,
            EvidenceMatchBasis.NOT_MATCHED,
            "One or more hierarchical table headers cannot be resolved.",
        )

    quote = anchor.source_quote
    if not quote:
        return _result(
            evidence_id,
            EvidenceValidationStatus.QUOTE_MISMATCH,
            source_ids,
            EvidenceMatchBasis.NOT_MATCHED,
            "Evidence has no exact source quote.",
        )
    basis, corrections = _quote_match(
        quote,
        raw_text,
        cleaned_text,
        document_id=anchor.document_id,
        page_index=locator.pdf_page_index,
        block_id=locator.source_block_id,
    )
    if basis == EvidenceMatchBasis.NOT_MATCHED:
        return _result(
            evidence_id,
            EvidenceValidationStatus.QUOTE_MISMATCH,
            source_ids,
            basis,
            "Quote is absent after allowed deterministic normalization.",
            corrections=corrections,
        )
    support_text = quote
    if expected_value is not None and not _value_supported(expected_value, support_text):
        return _result(
            evidence_id,
            EvidenceValidationStatus.VALUE_NOT_SUPPORTED,
            source_ids,
            basis,
            "Raw value is absent from the exact evidence quote.",
            corrections=corrections,
        )
    if expected_unit and not _term_supported(expected_unit, support_text):
        return _result(
            evidence_id,
            EvidenceValidationStatus.UNIT_NOT_SUPPORTED,
            source_ids,
            basis,
            "Raw unit is absent from the exact evidence quote.",
            corrections=corrections,
        )
    if expected_sample_terms and not _any_term_supported(
        expected_sample_terms,
        support_text,
    ):
        return _result(
            evidence_id,
            EvidenceValidationStatus.SAMPLE_MISMATCH,
            source_ids,
            basis,
            "Expected sample identity is absent from the evidence quote.",
            corrections=corrections,
        )
    if expected_method_terms and not _any_term_supported(
        expected_method_terms,
        support_text,
    ):
        return _result(
            evidence_id,
            EvidenceValidationStatus.METHOD_MISMATCH,
            source_ids,
            basis,
            "Expected test-method context is absent from the evidence quote.",
            corrections=corrections,
        )
    if anchor.evidence_method.casefold() == "ocr" or (
        anchor.ocr_confidence is not None and anchor.ocr_confidence < OCR_REVIEW_THRESHOLD
    ):
        return _result(
            evidence_id,
            EvidenceValidationStatus.OCR_REVIEW_REQUIRED,
            source_ids,
            basis,
            "OCR evidence requires human review.",
            corrections=corrections,
        )
    return _result(
        evidence_id,
        EvidenceValidationStatus.VALID,
        source_ids,
        basis,
        "Evidence locator, quote, value, unit, sample, and method are supported.",
        corrections=corrections,
    )


def _locate_text(
    anchor: EvidenceAnchor,
    artifact: ParsedDocumentArtifact,
) -> tuple[str, str, list[str], SourceTable | None] | None:
    locator = anchor.canonical_locator
    if locator is None:
        return None
    page = next(
        (
            item
            for item in artifact.pages
            if (locator.source_page_id and item.source_page_id == locator.source_page_id)
            or (locator.pdf_page_index is not None and item.page_index == locator.pdf_page_index)
        ),
        None,
    )
    block = next(
        (item for item in artifact.blocks if item.block_id == locator.source_block_id),
        None,
    )
    table = next(
        (item for item in artifact.tables if item.table_id == locator.source_table_id),
        None,
    )
    cells = (
        [cell for cell in table.cells if cell.cell_id in set(locator.source_cell_ids)]
        if table is not None
        else []
    )
    if locator.locator_type == EvidenceLocatorType.TABLE_CELL:
        if table is None or len(cells) != len(set(locator.source_cell_ids)):
            return None
        raw = "\n".join(cell.raw_text for cell in cells)
        cleaned = "\n".join(cell.cleaned_text for cell in cells)
        return raw, cleaned, [cell.cell_id for cell in cells], table
    if locator.locator_type == EvidenceLocatorType.SOURCE_BLOCK:
        if block is None:
            return None
        return block.raw_text, block.cleaned_text, [block.block_id], table
    if locator.locator_type == EvidenceLocatorType.CHARACTER_RANGE:
        source = block.raw_text if block is not None else (page.native_text if page else "")
        cleaned_source = (
            block.cleaned_text if block is not None else (page.cleaned_text if page else "")
        )
        if locator.character_start is None or locator.character_end is None:
            return None
        if locator.character_end > len(source):
            return None
        source_id = block.block_id if block is not None else _page_id(page)
        return (
            source[locator.character_start : locator.character_end],
            cleaned_source,
            [source_id],
            table,
        )
    if page is None:
        return None
    return page.native_text, page.cleaned_text, [_page_id(page)], table


def _page_id(page: object) -> str:
    source_page_id = getattr(page, "source_page_id", None)
    page_index = getattr(page, "page_index", None)
    return str(source_page_id or f"page-index:{page_index}")


def _quote_match(
    quote: str,
    raw_text: str,
    cleaned_text: str,
    *,
    document_id: str,
    page_index: int | None,
    block_id: str | None,
) -> tuple[EvidenceMatchBasis, list[str]]:
    if quote in raw_text:
        return EvidenceMatchBasis.RAW_EXACT, []
    normalized_quote, quote_corrections = normalize_text(
        quote,
        document_id=document_id,
        page_index=page_index,
        block_id=block_id,
    )
    normalized_source, source_corrections = normalize_text(
        raw_text,
        document_id=document_id,
        page_index=page_index,
        block_id=block_id,
    )
    if normalized_quote and normalized_quote in normalized_source:
        correction_types = [
            correction.correction_type for correction in (*quote_corrections, *source_corrections)
        ]
        return EvidenceMatchBasis.CLEANED_EXACT, correction_types
    if normalized_quote and normalized_quote in cleaned_text:
        return (
            EvidenceMatchBasis.CLEANED_EXACT,
            [correction.correction_type for correction in quote_corrections],
        )
    return EvidenceMatchBasis.NOT_MATCHED, []


def _header_path_supported(path: list[str], table: SourceTable | None) -> bool:
    if table is None:
        return False
    text = "\n".join(value for cell in table.cells for value in (cell.raw_text, cell.cleaned_text))
    return all(_term_supported(header, text) for header in path)


def _value_supported(value: float | str, text: str) -> bool:
    token = str(value).strip()
    if not token:
        return False
    if isinstance(value, (int, float)) or re.fullmatch(r"[-+]?\d+(?:\.\d+)?", token):
        pattern = rf"(?<![\d.]){re.escape(token)}(?![\d.])"
        return re.search(pattern, text) is not None
    return _term_supported(token, text)


def _term_supported(term: str, text: str) -> bool:
    def normalized(value: str) -> str:
        return re.sub(r"\s+", "", value).casefold()

    return normalized(term) in normalized(text)


def _any_term_supported(terms: list[str], text: str) -> bool:
    return any(term and _term_supported(term, text) for term in terms)


def _result(
    evidence_id: str,
    status: EvidenceValidationStatus,
    source_ids: list[str],
    basis: EvidenceMatchBasis,
    message: str,
    *,
    corrections: list[str] | None = None,
) -> EvidenceValidationResult:
    correction_types = corrections or []
    return EvidenceValidationResult(
        evidence_id=evidence_id,
        status=status,
        source_object_ids=source_ids,
        match_log=EvidenceMatchLog(
            evidence_id=evidence_id,
            basis=basis,
            source_object_ids=source_ids,
            normalization_version=(
                "literature-text-normalization-v1"
                if basis == EvidenceMatchBasis.CLEANED_EXACT
                else None
            ),
            correction_types=correction_types,
            fuzzy_matching_used=False,
        ),
        message=message,
    )


# Legacy Pilot field-evidence API remains below unchanged.


def validate_field_evidence(
    field: ExtractedField,
    *,
    pages: Iterable[PageArtifact],
    tables: Iterable[TableArtifact],
) -> LegacyEvidenceValidationResult:
    """Check page, quote, table, and raw value without trusting confidence."""

    if field.status == ExtractionStatus.NOT_FOUND:
        return LegacyEvidenceValidationResult(
            quote_found=True,
            page_valid=True,
            table_valid=True,
            value_supported=True,
            hallucination_suspected=False,
        )

    page_list = list(pages)
    page_by_index = {
        page.pdf_page_index if page.pdf_page_index is not None else index: page
        for index, page in enumerate(page_list)
    }
    page_by_number = {page.page_number: page for page in page_list}
    table_by_id = {table.table_id: table for table in tables}
    effective_page_index = field.pdf_page_index
    if effective_page_index is None and field.page_number in page_by_number and field.source_quote:
        legacy_page = page_by_number[field.page_number]
        if _normalize(field.source_quote) in _normalize(legacy_page.text):
            effective_page_index = (
                legacy_page.pdf_page_index
                if legacy_page.pdf_page_index is not None
                else legacy_page.page_number - 1
            )
    page_valid = effective_page_index in page_by_index
    table_valid = field.table_id is None or field.table_id in table_by_id
    quote_found = False
    value_supported = False
    warnings: list[str] = []

    if page_valid and field.source_quote:
        page_text = page_by_index[effective_page_index].text  # type: ignore[index]
        quote_found = _normalize(field.source_quote) in _normalize(page_text)
    if field.pdf_page_index is None and field.page_number is None:
        warnings.append("PDF page reference is missing")
    elif not page_valid:
        warnings.append("pdf_page_index is outside the parsed document")
    elif not quote_found:
        warnings.append("source_quote was not found on the attributed page")
    if not table_valid:
        warnings.append("table_id does not exist in tables.jsonl")

    if field.raw_value is None:
        value_supported = field.status != ExtractionStatus.EXTRACTED
    elif field.source_quote:
        value_supported = _value_is_supported(field.raw_value, field.source_quote)
        if not value_supported:
            warnings.append("raw_value is not supported by source_quote")

    hallucination_suspected = field.status == ExtractionStatus.EXTRACTED and (
        not quote_found or not page_valid or not table_valid or not value_supported
    )
    return LegacyEvidenceValidationResult(
        quote_found=quote_found,
        page_valid=page_valid,
        table_valid=table_valid,
        value_supported=value_supported,
        hallucination_suspected=hallucination_suspected,
        warnings=warnings,
    )


def invalidate_unsupported_field(
    field: ExtractedField,
    result: LegacyEvidenceValidationResult,
) -> ExtractedField:
    """Prevent unsupported model output from being treated as accepted data."""

    if result.accepted or field.status == ExtractionStatus.NOT_FOUND:
        return field
    return field.model_copy(
        update={
            "normalized_value": None,
            "status": ExtractionStatus.VALIDATION_ERROR,
            "warnings": [*field.warnings, *result.warnings],
        }
    )


def text_contains_material(name: str, pages: Iterable[PageArtifact]) -> bool:
    """Return whether a model-proposed material name occurs in source context."""

    normalized_name = _normalize(name)
    return bool(normalized_name) and any(normalized_name in _normalize(page.text) for page in pages)


def _value_is_supported(value: object, quote: str) -> bool:
    values = value if isinstance(value, list) else [value]
    normalized_quote = _normalize(quote)
    quote_numbers = {_canonical_number(item) for item in NUMBER.findall(quote)}
    for item in values:
        normalized_value = _normalize(str(item))
        if normalized_value in normalized_quote:
            continue
        if NUMBER.fullmatch(str(item).strip()) and _canonical_number(str(item)) in quote_numbers:
            continue
        return False
    return True


def _normalize(value: str) -> str:
    return WHITESPACE.sub(" ", value).strip().casefold()


def _canonical_number(value: str) -> str:
    try:
        return f"{float(value):.12g}"
    except ValueError:
        return value
