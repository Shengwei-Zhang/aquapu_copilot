"""Bounded, evidence-validated extraction and within-document experiment linking."""

import re
from collections import defaultdict
from typing import Any

from pydantic import BaseModel, Field

from backend.domain.enums import ComponentRole
from backend.domain.extraction_schemas import (
    CandidateSection,
    DocumentTestContext,
    ExtractedComponent,
    ExtractedField,
    ExtractionReport,
    ExtractionStatus,
    LiteratureExperimentExtraction,
    ReviewStatus,
)
from backend.domain.models import CharacterizationResult, ProcessConditions
from backend.services.literature.artifacts import PageArtifact, TableArtifact
from backend.services.literature.evidence_validation import (
    invalidate_unsupported_field,
    text_contains_material,
    validate_field_evidence,
)
from backend.services.literature.llm_runner import StructuredExtractionRunner
from backend.services.literature.prompts import load_prompt
from backend.services.material_normalization import MaterialNormalizer
from backend.services.unit_normalization import normalize_literature_unit

SCHEMA_VERSION = "literature-experiment-schema-v2"
ALLOWED_PROCESS_FIELDS = set(ProcessConditions.model_fields) - {"experiment_id"}
ALLOWED_CHARACTERIZATION_FIELDS = set(CharacterizationResult.model_fields) - {"experiment_id"}
ALLOWED_TEST_FIELDS = {
    "test_standard",
    "sample_width_mm",
    "temperature_c",
    "humidity_pct",
    "crosshead_speed_mm_min",
    "conditioning_time_h",
    "substrate",
}


class ProviderExperiment(BaseModel):
    """Provider-facing experiment fields without trusted system metadata."""

    source_experiment_id: ExtractedField
    experiment_name: ExtractedField
    formulation_family: ExtractedField
    substrate_a: ExtractedField
    substrate_b: ExtractedField
    components: list[ExtractedComponent] = Field(default_factory=list)
    process_conditions: dict[str, ExtractedField] = Field(default_factory=dict)
    characterization_results: dict[str, ExtractedField] = Field(default_factory=dict)
    test_conditions: dict[str, ExtractedField] = Field(default_factory=dict)
    source_table_ids: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    overall_confidence: float = Field(default=0.0, ge=0, le=1)


class ProviderExperimentBatch(BaseModel):
    experiments: list[ProviderExperiment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class RawProviderExperiment(BaseModel):
    """Transport-tolerant shape; all scientific validation remains local."""

    source_experiment_id: dict[str, Any] | str | None = None
    experiment_name: dict[str, Any] | str | None = None
    formulation_family: dict[str, Any] | str | None = None
    substrate_a: dict[str, Any] | str | None = None
    substrate_b: dict[str, Any] | str | None = None
    components: list[dict[str, Any]] = Field(default_factory=list)
    process_conditions: dict[str, Any] = Field(default_factory=dict)
    characterization_results: dict[str, Any] = Field(default_factory=dict)
    test_conditions: dict[str, Any] = Field(default_factory=dict)
    source_table_ids: list[str] = Field(default_factory=list)
    extraction_warnings: list[str] = Field(default_factory=list)
    overall_confidence: float = 0.0


class RawProviderExperimentBatch(BaseModel):
    experiments: list[RawProviderExperiment] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def extract_candidate_section(
    *,
    document_id: str,
    section: CandidateSection,
    pages: list[PageArtifact],
    tables: list[TableArtifact],
    runner: StructuredExtractionRunner,
    material_normalizer: MaterialNormalizer,
    model_name: str | None = None,
    force: bool = False,
    max_context_characters: int = 50000,
) -> list[LiteratureExperimentExtraction]:
    """Extract one bounded section and reject unsupported field evidence."""

    prompt, prompt_version = load_prompt("literature_experiment_extraction.txt")
    section_pages = [
        page for page in pages if section.page_start <= page.page_number <= section.page_end
    ]
    section_tables = [
        table
        for table in tables
        if table.table_id in section.related_table_ids
        or section.page_start <= table.page_number <= section.page_end
    ]
    context = _build_context(section_pages, section_tables, max_context_characters)
    context += (
        "\n\nOutput at most 10 explicit experiments. Every field object must use: "
        '{"raw_value": value|null, "normalized_value": value|null, '
        '"raw_unit": string|null, "normalized_unit": string|null, '
        '"status": "extracted|not_found|ambiguous|needs_review", '
        '"confidence": 0..1, "source_quote": string|null, '
        '"pdf_page_index": integer|null, "printed_page_label": string|null, '
        '"table_id": string|null, '
        '"extraction_method": "deepseek_experiment", "warnings": []}. '
        "Use only PDF_PAGE_INDEX values shown in the supplied context. "
        "Use null/not_found rather than omitting the five top-level identity fields."
    )
    response = runner.run(
        document_id=document_id,
        task_type="experiment_extraction",
        page_range=f"{section.page_start}-{section.page_end}",
        table_ids=[table.table_id for table in section_tables],
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        system_prompt=prompt,
        user_prompt=context,
        response_model=RawProviderExperimentBatch,
        force=force,
    )
    return [
        _validate_experiment(
            _coerce_provider_experiment(experiment),
            document_id=document_id,
            pages=section_pages,
            tables=section_tables,
            section_id=section.section_id,
            prompt_version=prompt_version,
            model_name=runner.last_model_name or model_name or "unknown",
            material_normalizer=material_normalizer,
        )
        for experiment in response.experiments
    ]


def _coerce_provider_experiment(raw: RawProviderExperiment) -> ProviderExperiment:
    components = []
    for value in raw.components:
        name = str(value.get("name_raw") or value.get("name") or "").strip()
        if not name:
            continue
        role_value = str(value.get("role") or ComponentRole.OTHER.value)
        try:
            role = ComponentRole(role_value)
        except ValueError:
            role = ComponentRole.OTHER
        source_pages = [
            int(page)
            for page in value.get("source_pages", [])
            if isinstance(page, int | float) and int(page) >= 1
        ]
        source_pdf_page_indices = [
            int(page)
            for page in value.get("source_pdf_page_indices", [])
            if isinstance(page, int | float) and int(page) >= 0
        ]
        components.append(
            ExtractedComponent(
                name_raw=name,
                name_normalized=None,
                abbreviation=_optional_text(value.get("abbreviation")),
                role=role,
                mass=_coerce_optional_field(value.get("mass")),
                mass_fraction=_coerce_optional_field(value.get("mass_fraction")),
                molar_amount=_coerce_optional_field(value.get("molar_amount")),
                equivalent_weight=_coerce_optional_field(value.get("equivalent_weight")),
                supplier_grade=_coerce_optional_field(value.get("supplier_grade")),
                source_pages=source_pages,
                source_pdf_page_indices=source_pdf_page_indices,
                source_printed_page_labels=[
                    str(item) for item in value.get("source_printed_page_labels", [])
                ],
                source_table_ids=[str(item) for item in value.get("source_table_ids", [])],
                warnings=[str(item) for item in value.get("warnings", [])],
            )
        )
    return ProviderExperiment(
        source_experiment_id=_coerce_field(raw.source_experiment_id),
        experiment_name=_coerce_field(raw.experiment_name),
        formulation_family=_coerce_field(raw.formulation_family),
        substrate_a=_coerce_field(raw.substrate_a),
        substrate_b=_coerce_field(raw.substrate_b),
        components=components,
        process_conditions={
            name: _coerce_field(value)
            for name, value in raw.process_conditions.items()
            if name in ALLOWED_PROCESS_FIELDS
        },
        characterization_results={
            name: _coerce_field(value)
            for name, value in raw.characterization_results.items()
            if name in ALLOWED_CHARACTERIZATION_FIELDS
        },
        test_conditions={
            name: _coerce_field(value)
            for name, value in raw.test_conditions.items()
            if name in ALLOWED_TEST_FIELDS
        },
        source_table_ids=raw.source_table_ids,
        extraction_warnings=raw.extraction_warnings,
        overall_confidence=min(max(raw.overall_confidence, 0.0), 1.0),
    )


def _coerce_optional_field(value: Any) -> ExtractedField | None:
    return None if value is None else _coerce_field(value)


def _coerce_field(value: Any) -> ExtractedField:
    if value is None:
        return ExtractedField.not_found("deepseek_experiment")
    if not isinstance(value, dict):
        return ExtractedField(
            raw_value=_supported_scalar(value),
            normalized_value=None,
            status=ExtractionStatus.VALIDATION_ERROR,
            confidence=0.0,
            extraction_method="deepseek_experiment",
            warnings=["Provider returned a value without field-level evidence."],
        )
    raw_value = value.get("raw_value")
    normalized_value = value.get("normalized_value")
    status_text = str(value.get("status") or "needs_review")
    try:
        status = ExtractionStatus(status_text)
    except ValueError:
        status = ExtractionStatus.NEEDS_REVIEW
    quote = _optional_text(value.get("source_quote"))
    pdf_page_index = _non_negative_int(value.get("pdf_page_index"))
    printed_page_label = _optional_text(value.get("printed_page_label"))
    page_number = _positive_int(value.get("page_number"))
    if status == ExtractionStatus.EXTRACTED and (
        not quote or (pdf_page_index is None and page_number is None)
    ):
        status = ExtractionStatus.VALIDATION_ERROR
        normalized_value = None
    if status == ExtractionStatus.NOT_FOUND:
        raw_value = normalized_value = None
    confidence_value = value.get("confidence", 0.0)
    confidence = float(confidence_value) if isinstance(confidence_value, int | float) else 0.0
    return ExtractedField(
        raw_value=_supported_value(raw_value),
        normalized_value=_supported_value(normalized_value),
        raw_unit=_optional_text(value.get("raw_unit") or value.get("unit")),
        normalized_unit=_optional_text(value.get("normalized_unit")),
        status=status,
        confidence=min(max(confidence, 0.0), 1.0),
        source_quote=quote,
        pdf_page_index=pdf_page_index,
        printed_page_label=printed_page_label,
        page_number=page_number,
        table_id=_optional_text(value.get("table_id")),
        extraction_method=_optional_text(value.get("extraction_method")) or "deepseek_experiment",
        warnings=[str(item) for item in value.get("warnings", [])],
    )


def _supported_value(value: Any) -> str | list[str] | float | int | None:
    if value is None or isinstance(value, str | float | int):
        return value
    if isinstance(value, list):
        return [str(item) for item in value]
    return str(value)


def _supported_scalar(value: Any) -> str | float | int:
    return value if isinstance(value, str | float | int) else str(value)


def _optional_text(value: Any) -> str | None:
    return str(value).strip() if value is not None and str(value).strip() else None


def _positive_int(value: Any) -> int | None:
    if isinstance(value, int | float) and int(value) >= 1:
        return int(value)
    return None


def _non_negative_int(value: Any) -> int | None:
    if isinstance(value, int | float) and int(value) >= 0:
        return int(value)
    return None


def merge_experiments(
    document_id: str,
    extractions: list[LiteratureExperimentExtraction],
) -> list[LiteratureExperimentExtraction]:
    """Merge only exact normalized experiment IDs inside one document."""

    grouped: dict[str, list[LiteratureExperimentExtraction]] = defaultdict(list)
    unlinked: list[LiteratureExperimentExtraction] = []
    for experiment in extractions:
        identifier = normalize_experiment_id(
            experiment.source_experiment_id.normalized_value
            or experiment.source_experiment_id.raw_value
        )
        if identifier is None:
            unlinked.append(experiment)
        else:
            grouped[identifier].append(experiment)

    merged = [_merge_group(document_id, identifier, group) for identifier, group in grouped.items()]
    return [*merged, *unlinked]


def normalize_experiment_id(value: object) -> str | None:
    """Normalize presentation-only differences while preserving the sample token."""

    if not isinstance(value, str) or not value.strip():
        return None
    normalized = value.casefold().strip()
    normalized = re.sub(r"^(?:sample|specimen|样品)\s*(?:id)?\s*[:#：]?\s*", "", normalized)
    return "".join(
        character
        for character in normalized
        if not character.isspace()
        and character not in {"-", "‐", "‑", "–", "—", "#", "＃"}
    )


def build_extraction_report(
    document_id: str,
    raw: list[LiteratureExperimentExtraction],
    merged: list[LiteratureExperimentExtraction],
    failed_section_errors: list[str] | None = None,
) -> ExtractionReport:
    fields = [field for experiment in merged for field in _all_fields(experiment)]
    warnings = [warning for experiment in merged for warning in experiment.extraction_warnings]
    failed_section_errors = failed_section_errors or []
    return ExtractionReport(
        document_id=document_id,
        raw_extraction_count=len(raw),
        merged_experiment_count=len(merged),
        extracted_field_count=sum(field.status == ExtractionStatus.EXTRACTED for field in fields),
        not_found_count=sum(field.status == ExtractionStatus.NOT_FOUND for field in fields),
        ambiguous_count=sum(field.status == ExtractionStatus.AMBIGUOUS for field in fields),
        validation_failure_count=sum(
            field.status == ExtractionStatus.VALIDATION_ERROR for field in fields
        ),
        invalid_page_count=sum(
            "pdf_page_index is outside" in warning
            for field in fields
            for warning in field.warnings
        ),
        missing_page_reference_count=sum(
            "PDF page reference is missing" in warning
            for field in fields
            for warning in field.warnings
        ),
        unsupported_component_count=sum(
            "unsupported" in warning.casefold()
            or "absent from the supplied context" in warning.casefold()
            for warning in warnings
        ),
        failed_section_count=len(failed_section_errors),
        warnings=[*warnings, *failed_section_errors],
    )


def build_document_test_context(pages: list[PageArtifact]) -> list[DocumentTestContext]:
    """Capture explicit document-level test methods without inferring standards."""

    definitions = (
        ("mechanical-tests", "Mechanical Tests:", "Lap Shear Tests:", ["tensile", "compression"]),
        ("lap-shear-tests", "Lap Shear Tests:", "Particle Size Distribution:", ["lap shear"]),
        (
            "particle-size-tests",
            "Particle Size Distribution:",
            "Electrical Measurement:",
            ["particle size"],
        ),
        (
            "electrical-tests",
            "Electrical Measurement:",
            "Real-Life Applications as Wearable Sensor:",
            ["conductivity", "resistance", "sensor"],
        ),
    )
    contexts: list[DocumentTestContext] = []
    for context_id, start_marker, end_marker, keywords in definitions:
        for page in pages:
            start = page.text.find(start_marker)
            if start < 0:
                continue
            end = page.text.find(end_marker, start + len(start_marker))
            quote = page.text[start : end if end >= 0 else len(page.text)].strip()
            contexts.append(
                DocumentTestContext(
                    context_id=context_id,
                    test_type=context_id,
                    source_quote=quote,
                    pdf_page_index=page.pdf_page_index or 0,
                    printed_page_label=page.printed_page_label,
                    applies_to_keywords=keywords,
                    warnings=[
                        "No formal test standard was stated; test_standard remains not_found."
                    ],
                )
            )
            break
    return contexts


def revalidate_experiment(
    experiment: LiteratureExperimentExtraction,
    *,
    pages: list[PageArtifact],
    tables: list[TableArtifact],
    material_normalizer: MaterialNormalizer,
    document_test_contexts: list[DocumentTestContext],
) -> LiteratureExperimentExtraction:
    """Re-run deterministic validation without another provider call."""

    stale_warning_fragments = (
        "page_number is outside",
        "pdf_page_index is outside",
        "PDF page reference is missing",
        "Both substrates are not explicitly supported",
        "Test standard is missing",
    )
    provider = ProviderExperiment(
        source_experiment_id=experiment.source_experiment_id,
        experiment_name=experiment.experiment_name,
        formulation_family=experiment.formulation_family,
        substrate_a=experiment.substrate_a,
        substrate_b=experiment.substrate_b,
        components=experiment.components,
        process_conditions=experiment.process_conditions,
        characterization_results=experiment.characterization_results,
        test_conditions=experiment.test_conditions,
        source_table_ids=experiment.source_table_ids,
        extraction_warnings=[
            warning
            for warning in experiment.extraction_warnings
            if not any(fragment in warning for fragment in stale_warning_fragments)
        ],
        overall_confidence=experiment.overall_confidence,
    )
    repaired = _validate_experiment(
        provider,
        document_id=experiment.document_id,
        pages=pages,
        tables=tables,
        section_id=experiment.source_section_id,
        prompt_version=experiment.prompt_version,
        model_name=experiment.model_name,
        material_normalizer=material_normalizer,
    )
    searchable = " ".join(
        [
            str(repaired.experiment_name.raw_value or ""),
            str(repaired.formulation_family.raw_value or ""),
            *repaired.process_conditions,
            *repaired.characterization_results,
        ]
    ).casefold()
    repaired.document_test_context_ids = [
        context.context_id
        for context in document_test_contexts
        if any(keyword in searchable for keyword in context.applies_to_keywords)
    ]
    repaired.review_status = experiment.review_status
    return repaired


def _validate_experiment(
    provider: ProviderExperiment,
    *,
    document_id: str,
    pages: list[PageArtifact],
    tables: list[TableArtifact],
    section_id: str | None,
    prompt_version: str,
    model_name: str,
    material_normalizer: MaterialNormalizer,
) -> LiteratureExperimentExtraction:
    warnings = list(provider.extraction_warnings)

    def checked(field: ExtractedField, field_name: str) -> ExtractedField:
        field = _resolve_page_reference(field, pages)
        field = _attach_exact_evidence(field, pages)
        result = validate_field_evidence(field, pages=pages, tables=tables)
        if (
            result.accepted
            and field.status == ExtractionStatus.VALIDATION_ERROR
            and field.raw_value is not None
        ):
            field = field.model_copy(
                update={
                    "normalized_value": field.normalized_value or field.raw_value,
                    "status": ExtractionStatus.EXTRACTED,
                }
            )
        if not result.accepted and field.status != ExtractionStatus.NOT_FOUND:
            warnings.extend(f"{field_name}: {warning}" for warning in result.warnings)
        return _normalize_field(
            field_name,
            invalidate_unsupported_field(field, result),
        )

    source_experiment_id = checked(
        provider.source_experiment_id,
        "source_experiment_id",
    )
    experiment_name = checked(provider.experiment_name, "experiment_name")
    formulation_family = checked(
        provider.formulation_family,
        "formulation_family",
    )
    substrate_a = checked(provider.substrate_a, "substrate_a")
    substrate_b = checked(provider.substrate_b, "substrate_b")
    if (
        substrate_a.status != ExtractionStatus.EXTRACTED
        or substrate_b.status != ExtractionStatus.EXTRACTED
    ):
        warnings.append("Both substrates are not explicitly supported and require review.")

    components: list[ExtractedComponent] = []
    valid_table_ids = {table.table_id for table in tables}
    for component in provider.components:
        normalization = material_normalizer.normalize(component.name_raw)
        material_pages = [
            page.page_number for page in pages if text_contains_material(component.name_raw, [page])
        ]
        if not material_pages:
            warnings.append(
                f"Component '{component.name_raw}' was absent from the supplied context."
            )
            continue
        component.name_normalized = normalization.canonical_name
        component.source_pages = sorted(set(component.source_pages + material_pages))
        component.source_pdf_page_indices = sorted(
            {
                *component.source_pdf_page_indices,
                *(
                    page.pdf_page_index
                    for page in pages
                    if page.page_number in material_pages and page.pdf_page_index is not None
                ),
            }
        )
        component.source_printed_page_labels = sorted(
            {
                *component.source_printed_page_labels,
                *(
                    page.printed_page_label
                    for page in pages
                    if page.page_number in material_pages and page.printed_page_label is not None
                ),
            }
        )
        component.source_table_ids = [
            table_id for table_id in component.source_table_ids if table_id in valid_table_ids
        ]
        component.warnings.extend(normalization.warnings)
        if component.mass is not None and component.mass_fraction is not None:
            component.warnings.append(
                "Mass and mass fraction were both reported; consistency requires review."
            )
        for field_name in (
            "mass",
            "mass_fraction",
            "molar_amount",
            "equivalent_weight",
            "supplier_grade",
        ):
            value = getattr(component, field_name)
            if value is not None:
                setattr(component, field_name, checked(value, f"components.{field_name}"))
        components.append(component)

    process = {
        name: checked(value, f"process_conditions.{name}")
        for name, value in provider.process_conditions.items()
    }
    characterization = {
        name: checked(value, f"characterization_results.{name}")
        for name, value in provider.characterization_results.items()
    }
    test_conditions = {
        name: checked(value, f"test_conditions.{name}")
        for name, value in provider.test_conditions.items()
    }
    _apply_business_rules(
        components,
        process,
        characterization,
        test_conditions,
        warnings,
    )
    return LiteratureExperimentExtraction(
        document_id=document_id,
        source_experiment_id=source_experiment_id,
        experiment_name=experiment_name,
        formulation_family=formulation_family,
        substrate_a=substrate_a,
        substrate_b=substrate_b,
        components=components,
        process_conditions=process,
        characterization_results=characterization,
        test_conditions=test_conditions,
        source_table_ids=sorted(set(provider.source_table_ids).intersection(valid_table_ids)),
        source_section_id=section_id,
        extraction_warnings=warnings,
        overall_confidence=provider.overall_confidence,
        review_status=ReviewStatus.PENDING,
        prompt_version=prompt_version,
        schema_version=SCHEMA_VERSION,
        model_name=model_name,
    )


def _resolve_page_reference(
    field: ExtractedField,
    pages: list[PageArtifact],
) -> ExtractedField:
    if not field.source_quote:
        return field
    normalized_quote = " ".join(field.source_quote.split()).casefold()

    def quote_is_on(page: PageArtifact) -> bool:
        return normalized_quote in " ".join(page.text.split()).casefold()

    page_by_index = {
        page.pdf_page_index: page for page in pages if page.pdf_page_index is not None
    }
    resolved = (
        page_by_index.get(field.pdf_page_index)
        if field.pdf_page_index is not None
        else None
    )
    if resolved is None and field.page_number is not None:
        resolved = next(
            (page for page in pages if page.page_number == field.page_number and quote_is_on(page)),
            None,
        )
    if resolved is None:
        matches = [page for page in pages if quote_is_on(page)]
        resolved = matches[0] if len(matches) == 1 else None
    if resolved is None or not quote_is_on(resolved):
        return field
    return field.model_copy(
        update={
            "pdf_page_index": resolved.pdf_page_index,
            "printed_page_label": resolved.printed_page_label,
            "page_number": resolved.page_number,
            "warnings": [
                warning
                for warning in field.warnings
                if "page_number is outside" not in warning
                and "pdf_page_index is outside" not in warning
                and "PDF page reference is missing" not in warning
            ],
        }
    )


def _attach_exact_evidence(
    field: ExtractedField,
    pages: list[PageArtifact],
) -> ExtractedField:
    if field.source_quote or field.raw_value is None:
        return field
    if not isinstance(field.raw_value, str | int | float):
        return field
    needle = str(field.raw_value).strip()
    if len(needle) < 2:
        return field
    pattern = re.compile(re.escape(needle), re.IGNORECASE)
    for page in pages:
        match = pattern.search(page.text)
        if match is None:
            continue
        start = max(0, match.start() - 80)
        end = min(len(page.text), match.end() + 80)
        return field.model_copy(
            update={
                "normalized_value": field.normalized_value or field.raw_value,
                "status": ExtractionStatus.EXTRACTED,
                "source_quote": page.text[start:end].strip(),
                "pdf_page_index": page.pdf_page_index,
                "printed_page_label": page.printed_page_label,
                "page_number": page.page_number,
                "extraction_method": (f"{field.extraction_method}+exact_match_python"),
            }
        )
    return field


def _normalize_field(field_name: str, field: ExtractedField) -> ExtractedField:
    if (
        field.status != ExtractionStatus.EXTRACTED
        or not isinstance(field.raw_value, int | float)
        or not field.raw_unit
    ):
        return field
    measurement_type = _measurement_type(field_name)
    if measurement_type is None:
        return field
    normalized = normalize_literature_unit(
        float(field.raw_value),
        field.raw_unit,
        measurement_type,
    )
    if normalized.normalized_value is None:
        return field.model_copy(
            update={
                "normalized_value": None,
                "normalized_unit": None,
                "status": ExtractionStatus.NEEDS_REVIEW,
                "warnings": [
                    *field.warnings,
                    normalized.warning or "Unit requires review.",
                ],
            }
        )
    return field.model_copy(
        update={
            "normalized_value": normalized.normalized_value,
            "normalized_unit": normalized.normalized_unit,
            "sample_width_mm": normalized.sample_width_mm,
            "extraction_method": (f"{field.extraction_method}+calculated_python"),
        }
    )


def _measurement_type(field_name: str) -> str | None:
    lowered = field_name.casefold()
    if "mass_fraction" in lowered or "wt_pct" in lowered:
        return "mass_fraction"
    if lowered.endswith(".mass") or "mass_g" in lowered:
        return "mass"
    if "temperature" in lowered or lowered.endswith("_c"):
        return "temperature"
    if "time" in lowered:
        return "time"
    if "viscosity" in lowered or "黏度" in lowered or "粘度" in lowered:
        return "viscosity"
    if "peel" in lowered or "剥离" in lowered:
        return "peel"
    if any(term in lowered for term in ("strength", "shear", "强度")):
        return "strength"
    if "particle" in lowered or "粒径" in lowered:
        return "particle_size"
    if "solid" in lowered or "固含量" in lowered:
        return "solid_content"
    return None


def _apply_business_rules(
    components: list[ExtractedComponent],
    process: dict[str, ExtractedField],
    characterization: dict[str, ExtractedField],
    test_conditions: dict[str, ExtractedField],
    warnings: list[str],
) -> None:
    fractions = [
        component.mass_fraction.normalized_value
        for component in components
        if component.mass_fraction is not None
        and isinstance(component.mass_fraction.normalized_value, int | float)
    ]
    if fractions and not 98 <= sum(float(value) for value in fractions) <= 102:
        warnings.append("Component mass fractions do not sum to approximately 100%.")
    nco_oh = process.get("nco_oh_ratio")
    if (
        nco_oh
        and isinstance(nco_oh.normalized_value, int | float)
        and float(nco_oh.normalized_value) <= 0
    ):
        warnings.append("NCO/OH ratio must be greater than zero.")
    for name, field in characterization.items():
        value = field.normalized_value
        if not isinstance(value, int | float):
            continue
        if "viscosity" in name.casefold() and float(value) < 0:
            warnings.append("Viscosity cannot be negative.")
        if "solid" in name.casefold() and not 0 <= float(value) <= 100:
            warnings.append("Solid content must be between 0 and 100%.")
    if not any("standard" in name.casefold() for name in test_conditions):
        warnings.append("Test standard is missing and requires review.")


def _merge_group(
    document_id: str,
    identifier: str,
    group: list[LiteratureExperimentExtraction],
) -> LiteratureExperimentExtraction:
    base = group[0].model_copy(deep=True)
    base.document_id = document_id
    base.source_experiment_id.normalized_value = identifier
    for other in group[1:]:
        base.process_conditions = _merge_field_maps(
            base.process_conditions,
            other.process_conditions,
        )
        base.characterization_results = _merge_field_maps(
            base.characterization_results,
            other.characterization_results,
        )
        base.test_conditions = _merge_field_maps(
            base.test_conditions,
            other.test_conditions,
        )
        existing_components = {
            (component.name_normalized or component.name_raw).casefold()
            for component in base.components
        }
        base.components.extend(
            component
            for component in other.components
            if (component.name_normalized or component.name_raw).casefold()
            not in existing_components
        )
        base.source_table_ids = sorted(set(base.source_table_ids + other.source_table_ids))
        base.extraction_warnings.extend(other.extraction_warnings)
    return base


def _merge_field_maps(
    left: dict[str, ExtractedField],
    right: dict[str, ExtractedField],
) -> dict[str, ExtractedField]:
    result = dict(left)
    for name, value in right.items():
        if name not in result or result[name].status == ExtractionStatus.NOT_FOUND:
            result[name] = value
            continue
        existing = result[name]
        if (
            existing.normalized_value != value.normalized_value
            and value.status != ExtractionStatus.NOT_FOUND
        ):
            result[name] = ExtractedField(
                raw_value=_candidate_values(existing.raw_value, value.raw_value),
                normalized_value=None,
                status=ExtractionStatus.AMBIGUOUS,
                confidence=min(existing.confidence, value.confidence),
                extraction_method="within_document_exact_id_merge",
                warnings=["Conflicting values require human review."],
            )
    return result


def _candidate_values(left: object, right: object) -> list[str]:
    return list(dict.fromkeys([str(left), str(right)]))


def _all_fields(
    experiment: LiteratureExperimentExtraction,
) -> list[ExtractedField]:
    fields = [
        experiment.source_experiment_id,
        experiment.experiment_name,
        experiment.formulation_family,
        experiment.substrate_a,
        experiment.substrate_b,
        *experiment.process_conditions.values(),
        *experiment.characterization_results.values(),
        *experiment.test_conditions.values(),
    ]
    for component in experiment.components:
        fields.extend(
            value
            for value in (
                component.mass,
                component.mass_fraction,
                component.molar_amount,
                component.equivalent_weight,
                component.supplier_grade,
            )
            if value is not None
        )
    return fields


def _build_context(
    pages: list[PageArtifact],
    tables: list[TableArtifact],
    max_characters: int,
) -> str:
    blocks = [
        (
            f"[PDF_PAGE_INDEX {page.pdf_page_index} | "
            f"PRINTED_PAGE_LABEL {page.printed_page_label or 'unknown'}]\n{page.text}"
        )
        for page in pages
    ]
    blocks.extend(
        (
            f"[TABLE {table.table_id} PDF_PAGE_INDEX {table.page_number - 1}]\n"
            f"Title: {table.title or 'unknown'}\nRows: {table.rows}"
        )
        for table in tables
    )
    context = "\n\n".join(blocks)
    return context[:max_characters]
