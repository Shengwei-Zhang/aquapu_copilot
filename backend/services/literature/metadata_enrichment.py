"""Evidence-grounded metadata enrichment for parsed literature documents."""

import re
from pathlib import Path

from pydantic import BaseModel

from backend.domain.extraction_schemas import (
    DoiCandidate,
    ExtractedField,
    ExtractionStatus,
    LiteratureMetadataExtraction,
)
from backend.services.literature.artifacts import (
    CorpusManifestRecord,
    PageArtifact,
)
from backend.services.literature.evidence_validation import (
    invalidate_unsupported_field,
    validate_field_evidence,
)
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.literature.prompts import load_prompt

SCHEMA_VERSION = "literature-metadata-schema-v1"
DOI_PATTERN = re.compile(
    r"10\.\d{4,9}/[-._;()/:A-Z0-9]+",
    re.IGNORECASE,
)


class MetadataFieldsResponse(BaseModel):
    """Provider response excluding deterministic and external fields."""

    title: ExtractedField
    authors: ExtractedField
    year: ExtractedField
    language: ExtractedField
    document_type: ExtractedField
    journal_or_university: ExtractedField
    doi: ExtractedField
    abstract: ExtractedField
    keywords: ExtractedField
    research_topic: ExtractedField
    polymer_system: ExtractedField
    substrate_types: ExtractedField
    target_properties: ExtractedField
    warnings: list[str] = []


def extract_doi_candidates(pages: list[PageArtifact]) -> list[DoiCandidate]:
    """Find DOI candidates locally and retain all source positions."""

    candidates: list[DoiCandidate] = []
    seen: set[tuple[str, int]] = set()
    for page in pages:
        for match in DOI_PATTERN.finditer(page.text):
            value = match.group(0).rstrip(".,;)")
            key = (value.casefold(), page.page_number)
            if key in seen:
                continue
            seen.add(key)
            start = max(0, match.start() - 80)
            end = min(len(page.text), match.end() + 80)
            candidates.append(
                DoiCandidate(
                    value=value,
                    page_number=page.page_number,
                    source_quote=page.text[start:end].strip(),
                )
            )
    return candidates


def enrich_metadata(
    *,
    record: CorpusManifestRecord,
    pages: list[PageArtifact],
    pdf_metadata: dict[str, object],
    runner: StructuredExtractionRunner,
    model_name: str | None = None,
    force: bool = False,
) -> LiteratureMetadataExtraction:
    """Extract metadata from bounded front/back matter and validate every field."""

    prompt, prompt_version = load_prompt("literature_metadata_extraction.txt")
    doi_candidates = extract_doi_candidates(pages)
    selected_pages = _metadata_pages(pages)
    context = _metadata_context(selected_pages, pdf_metadata, doi_candidates)
    response = runner.run(
        document_id=record.document_id,
        task_type="metadata_enrichment",
        page_range=_page_range(selected_pages),
        table_ids=[],
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        system_prompt=prompt,
        user_prompt=context,
        response_model=MetadataFieldsResponse,
        force=force,
    )
    fields = response.model_dump(exclude={"warnings"})
    fields["doi"] = _resolve_doi(response.doi, doi_candidates)
    validated = {
        name: invalidate_unsupported_field(
            ExtractedField.model_validate(value),
            validate_field_evidence(
                ExtractedField.model_validate(value),
                pages=pages,
                tables=[],
            ),
        )
        for name, value in fields.items()
    }
    return LiteratureMetadataExtraction(
        document_id=record.document_id,
        **validated,
        doi_candidates=doi_candidates,
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        model_name=runner.last_model_name or model_name or "unknown",
        warnings=response.warnings,
    )


def load_pdf_metadata(interim_dir: Path, document_id: str) -> dict[str, object]:
    """Load parser metadata without exposing deterministic fields to model updates."""

    path = interim_dir / document_id / "document.json"
    if not path.exists():
        path = interim_dir / "document.json"
    if not path.exists():
        return {}
    import json

    value = json.loads(path.read_text(encoding="utf-8"))
    metadata = value.get("pdf_metadata", {}) if isinstance(value, dict) else {}
    return metadata if isinstance(metadata, dict) else {}


def _resolve_doi(
    model_field: ExtractedField,
    candidates: list[DoiCandidate],
) -> ExtractedField:
    unique = {candidate.value.casefold(): candidate for candidate in candidates}
    if len(unique) == 1:
        candidate = next(iter(unique.values()))
        return ExtractedField(
            raw_value=candidate.value,
            normalized_value=candidate.value.lower(),
            status=ExtractionStatus.EXTRACTED,
            confidence=1.0,
            source_quote=candidate.source_quote,
            page_number=candidate.page_number,
            extraction_method="regex",
        )
    if len(unique) > 1 and model_field.status == ExtractionStatus.NOT_FOUND:
        return ExtractedField(
            raw_value=[candidate.value for candidate in unique.values()],
            normalized_value=None,
            status=ExtractionStatus.AMBIGUOUS,
            confidence=0.0,
            extraction_method="regex",
            warnings=["Multiple DOI candidates require human review."],
        )
    return model_field


def _metadata_pages(pages: list[PageArtifact]) -> list[PageArtifact]:
    if len(pages) <= 7:
        return pages
    selected_numbers = {page.page_number for page in pages[:5]}
    selected_numbers.update(page.page_number for page in pages[-2:])
    return [page for page in pages if page.page_number in selected_numbers]


def _metadata_context(
    pages: list[PageArtifact],
    pdf_metadata: dict[str, object],
    doi_candidates: list[DoiCandidate],
) -> str:
    excerpts = "\n\n".join(f"[PAGE {page.page_number}]\n{page.text[:9000]}" for page in pages)
    candidate_text = "\n".join(
        f"- {candidate.value} on page {candidate.page_number}" for candidate in doi_candidates
    )
    safe_metadata = {
        key: value
        for key, value in pdf_metadata.items()
        if key in {"title", "author", "subject", "keywords", "creator"}
    }
    return (
        f"Parser PDF metadata (hints only): {safe_metadata}\n"
        f"Deterministic DOI candidates:\n{candidate_text or '- none'}\n\n"
        f"Bounded page excerpts:\n{excerpts}"
    )


def _page_range(pages: list[PageArtifact]) -> str:
    return ",".join(str(page.page_number) for page in pages)
