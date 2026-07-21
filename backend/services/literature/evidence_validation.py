"""Validate model evidence against deterministic page and table artifacts."""

import re
from collections.abc import Iterable

from backend.domain.extraction_schemas import (
    EvidenceValidationResult,
    ExtractedField,
    ExtractionStatus,
)
from backend.services.literature.artifacts import PageArtifact, TableArtifact

WHITESPACE = re.compile(r"\s+")
NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def validate_field_evidence(
    field: ExtractedField,
    *,
    pages: Iterable[PageArtifact],
    tables: Iterable[TableArtifact],
) -> EvidenceValidationResult:
    """Check page, quote, table, and raw value without trusting confidence."""

    if field.status == ExtractionStatus.NOT_FOUND:
        return EvidenceValidationResult(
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
    return EvidenceValidationResult(
        quote_found=quote_found,
        page_valid=page_valid,
        table_valid=table_valid,
        value_supported=value_supported,
        hallucination_suspected=hallucination_suspected,
        warnings=warnings,
    )


def invalidate_unsupported_field(
    field: ExtractedField,
    result: EvidenceValidationResult,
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
