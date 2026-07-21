"""Traceable extraction of structured experiment fields from lab reports."""

import hashlib
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.core.exceptions import ImportFileError
from backend.domain.models import CharacterizationResult, ProcessConditions, ProvenanceRecord
from backend.domain.report_extraction import (
    ExtractedField,
    ExtractionPayload,
    ReportExtractionCommitRequest,
    ReportExtractionCommitResponse,
    ReportExtractionPreview,
)
from backend.llm.base import TextGenerationClient
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.document_parser import parse_document
from backend.services.experiment_import import CANONICAL_FIELDS, build_import_bundle
from backend.services.unit_normalization import normalize_unit

ALLOWED_FIELDS = (
    set(CANONICAL_FIELDS)
    | set(ProcessConditions.model_fields)
    | set(CharacterizationResult.model_fields)
)
NUMERIC_PATTERNS: tuple[tuple[str, str, str | None], ...] = (
    ("nco_oh_ratio", r"\bNCO\s*/\s*OH(?:\s+(?:was|ratio))?\s*[:=]?\s*(\d+(?:\.\d+)?)", None),
    (
        "solid_content_pct",
        r"\b(?:dispersion\s+)?solids?\s+(?:were|was)?\s*(\d+(?:\.\d+)?)\s*%",
        "%",
    ),
    ("viscosity_mpas", r"\bviscosity\s+(?:was)?\s*(\d+(?:\.\d+)?)\s*(mPa[·.]?s|cP)", "mPa·s"),
    ("dry_peel_n_15mm", r"\bdry\s+peel(?:\s+\w+)?\s*(\d+(?:\.\d+)?)\s*N\s*/\s*15\s*mm", "N/15mm"),
    ("wet_peel_n_15mm", r"\bwet\s+peel(?:\s+\w+)?\s*(\d+(?:\.\d+)?)\s*N\s*/\s*15\s*mm", "N/15mm"),
    ("drying_temperature_c", r"\bdrying\s+at\s+(\d+(?:\.\d+)?)\s*°?\s*C", "C"),
    ("drying_time_min", r"\bdrying.*?\bfor\s+(\d+(?:\.\d+)?)\s*min", "min"),
    ("activation_temperature_c", r"\bactivation\s+at\s+(\d+(?:\.\d+)?)\s*°?\s*C", "C"),
    ("bonding_pressure_mpa", r"\bbonding\s+pressure\s+(\d+(?:\.\d+)?)\s*MPa", "MPa"),
    ("particle_size_nm", r"\bparticle\s+size\s+(\d+(?:\.\d+)?)\s*nm", "nm"),
    ("ph", r"\bpH\s+(?:was)?\s*(\d+(?:\.\d+)?)", None),
    ("replicate_count", r"\b(\d+)\s+replicates?\s+(?:were\s+)?tested", None),
    ("standard_deviation", r"\bstandard\s+deviation\s+(\d+(?:\.\d+)?)", None),
    ("conditioning_time_h", r"\bconditioning\s+lasted\s+(\d+(?:\.\d+)?)\s*h", "h"),
)


def preview_report_extraction(
    *,
    content: bytes,
    filename: str,
    settings: Settings,
    generation_client: TextGenerationClient | None,
) -> ReportExtractionPreview:
    """Parse and extract candidate fields without writing data."""

    if len(content) > settings.max_upload_size_mb * 1024 * 1024:
        raise ImportFileError(
            f"The uploaded report exceeds the {settings.max_upload_size_mb} MB limit."
        )
    parsed = parse_document(content, filename)
    deterministic = _deterministic_fields(parsed.segments)
    generated: list[ExtractedField] = []
    warnings = list(parsed.warnings)
    if generation_client is not None:
        source = "\n\n".join(
            f"[PAGE {segment.page_number or 1}]\n{segment.text}" for segment in parsed.segments
        )
        try:
            payload = generation_client.generate_structured(
                (
                    "Extract only explicitly stated polymer experiment fields. Use canonical "
                    "field names from the allowlist. Copy a short exact source quote for every "
                    "value. Use null for explicitly missing values. Never infer or calculate."
                ),
                f"Allowed fields: {sorted(ALLOWED_FIELDS)}\n\nReport:\n{source}",
                ExtractionPayload,
            )
            generated = _validate_generated_fields(payload.fields, parsed.segments)
        except Exception:
            warnings.append(
                "DeepSeek extraction was unavailable or invalid; deterministic extraction was used."
            )
    merged = {field.field: field for field in generated}
    merged.update({field.field: field for field in deterministic})
    if not merged:
        warnings.append("No supported experiment fields were found.")
    return ReportExtractionPreview(
        filename=Path(filename).name,
        page_count=parsed.page_count,
        fields=sorted(merged.values(), key=lambda item: item.field),
        warnings=warnings,
    )


def commit_report_extraction(
    request: ReportExtractionCommitRequest,
    *,
    repository: ExperimentRepository,
    reviewer: str = "streamlit_user",
) -> ReportExtractionCommitResponse:
    """Persist explicitly reviewed values and field-level provenance."""

    values = {
        field.field: _normalize_measurement(field)
        for field in request.fields
        if field.field in ALLOWED_FIELDS and field.status != "missing"
    }
    experiment_id = values.get("experiment_id")
    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ImportFileError("A reviewed experiment_id is required before persistence.")
    experiment_id = experiment_id.strip()
    if repository.exists(experiment_id):
        return ReportExtractionCommitResponse(
            experiment_id=experiment_id,
            inserted=False,
            field_count=len(values),
            message="The experiment already exists and was not overwritten.",
        )
    values["experiment_id"] = experiment_id
    values["data_quality_status"] = "reviewed"
    digest = hashlib.sha256(
        repr([(field.field, field.value, field.source_text) for field in request.fields]).encode()
    ).hexdigest()
    bundle = build_import_bundle(
        values,
        filename=Path(request.filename).name,
        source_id=digest,
        row_number=1,
    )
    bundle.experiment.source_type = "llm_report_extraction"
    for field_name in ProcessConditions.model_fields:
        if field_name != "experiment_id" and field_name in values:
            setattr(bundle.process_conditions, field_name, values[field_name])
    for field_name in CharacterizationResult.model_fields:
        if field_name != "experiment_id" and field_name in values:
            setattr(bundle.characterization_results, field_name, values[field_name])
    bundle = replace(
        bundle,
        provenance=[
            ProvenanceRecord(
                record_id=f"PROV-{digest[:10]}-{index}"[:100],
                experiment_id=experiment_id,
                source_document=Path(request.filename).name,
                page_number=field.page_number,
                source_text=field.source_text,
                extraction_method="deepseek_reviewed",
                extraction_confidence=field.confidence,
                reviewed_by=reviewer,
            )
            for index, field in enumerate(request.fields)
            if field.field in values
        ],
    )
    repository.add(bundle)
    return ReportExtractionCommitResponse(
        experiment_id=experiment_id,
        inserted=True,
        field_count=len(values),
        message="Reviewed report fields were persisted with source provenance.",
    )


def _deterministic_fields(segments: list[Any]) -> list[ExtractedField]:
    fields: list[ExtractedField] = []
    for segment in segments:
        for field_name, pattern, unit in NUMERIC_PATTERNS:
            match = re.search(pattern, segment.text, flags=re.IGNORECASE)
            if not match:
                continue
            raw = match.group(1)
            value: float | int = float(raw)
            if field_name == "replicate_count":
                value = int(value)
            fields.append(
                ExtractedField(
                    field=field_name,
                    value=value,
                    unit=unit,
                    source_text=match.group(0),
                    page_number=segment.page_number,
                    confidence=1.0,
                )
            )
        missing_wet = re.search(
            r"\bwet\s+peel\s+was\s+not\s+measured\b",
            segment.text,
            flags=re.IGNORECASE,
        )
        if missing_wet:
            fields.append(
                ExtractedField(
                    field="wet_peel_n_15mm",
                    value=None,
                    unit="N/15mm",
                    source_text=missing_wet.group(0),
                    page_number=segment.page_number,
                    confidence=1.0,
                    status="missing",
                )
            )
        word_replicates = re.search(
            r"\b(one|two|three|four|five|six|seven|eight|nine|ten)\s+replicates?\s+"
            r"(?:were\s+)?tested",
            segment.text,
            flags=re.IGNORECASE,
        )
        if word_replicates:
            count = {
                "one": 1,
                "two": 2,
                "three": 3,
                "four": 4,
                "five": 5,
                "six": 6,
                "seven": 7,
                "eight": 8,
                "nine": 9,
                "ten": 10,
            }[word_replicates.group(1).lower()]
            fields.append(
                ExtractedField(
                    field="replicate_count",
                    value=count,
                    source_text=word_replicates.group(0),
                    page_number=segment.page_number,
                    confidence=1.0,
                )
            )
    return fields


def _validate_generated_fields(
    fields: list[ExtractedField],
    segments: list[Any],
) -> list[ExtractedField]:
    source_by_page: dict[int, str] = {}
    for segment in segments:
        page = segment.page_number or 1
        source_by_page[page] = f"{source_by_page.get(page, '')}\n{segment.text}"
    valid = []
    for field in fields:
        page = field.page_number or 1
        source = source_by_page.get(page, "")
        source_quote_is_valid = _normalize_text(field.source_text) in _normalize_text(source)
        if field.field in ALLOWED_FIELDS and source_quote_is_valid:
            valid.append(field)
    return valid


def _normalize_measurement(field: ExtractedField) -> Any:
    if not isinstance(field.value, int | float) or not field.unit:
        return field.value
    measurement_type = None
    if field.field == "viscosity_mpas":
        measurement_type = "viscosity_mpas"
    elif field.field in {"dry_peel_n_15mm", "wet_peel_n_15mm"}:
        measurement_type = "peel_n_15mm"
    elif field.field.endswith("_mass_g"):
        measurement_type = "mass_g"
    if measurement_type is None:
        return field.value
    return normalize_unit(float(field.value), field.unit, measurement_type).value


def _normalize_text(value: str) -> str:
    return " ".join(value.lower().split())
