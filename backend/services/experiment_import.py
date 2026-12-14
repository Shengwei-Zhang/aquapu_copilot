"""Review-first CSV/XLSX experiment import pipeline."""

import csv
import hashlib
import io
import json
import math
import re
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Any, Literal

from openpyxl import load_workbook
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from backend.core.config import Settings
from backend.core.exceptions import ImportFileError
from backend.domain.enums import ComponentRole
from backend.domain.ingestion import (
    ImportCommitResponse,
    ImportIssue,
    ImportPreviewResponse,
    ImportRowPreview,
)
from backend.domain.models import (
    CharacterizationResult,
    Experiment,
    FormulationComponent,
    ImportedComponentAmount,
    ProcessConditions,
    ProvenanceRecord,
)
from backend.domain.validation_rules import COMPONENT_MASS_FIELDS, validate_import_row
from backend.repositories.experiment_repository import (
    ExperimentBundle,
    ExperimentRepository,
)
from backend.services.material_normalization import resolve_material_identity
from backend.services.unit_normalization import normalize_unit

CANONICAL_FIELDS = (
    "experiment_id",
    "experiment_date",
    "formulation_family",
    "substrate_a",
    "substrate_b",
    "operator",
    "notes",
    "components_json",
    "polyol_name",
    "polyol_mass_g",
    "diisocyanate_name",
    "diisocyanate_mass_g",
    "dmpa_mass_g",
    "chain_extender_mass_g",
    "neutralizer_mass_g",
    "water_mass_g",
    "nco_oh_ratio",
    "neutralization_degree_pct",
    "prepolymer_temperature_c",
    "dispersion_speed_rpm",
    "drying_temperature_c",
    "activation_temperature_c",
    "bonding_pressure_mpa",
    "solid_content_pct",
    "ph",
    "viscosity_value",
    "viscosity_unit",
    "viscosity_mpas",
    "dry_peel_value",
    "dry_peel_unit",
    "dry_peel_n_15mm",
    "wet_peel_value",
    "wet_peel_unit",
    "wet_peel_n_15mm",
    "failure_mode",
    "test_standard",
    "replicate_count",
    "standard_deviation",
)

TEXT_FIELDS = {
    "experiment_id",
    "formulation_family",
    "substrate_a",
    "substrate_b",
    "operator",
    "notes",
    "polyol_name",
    "diisocyanate_name",
    "viscosity_unit",
    "dry_peel_unit",
    "wet_peel_unit",
    "failure_mode",
    "test_standard",
}
FLOAT_FIELDS = {
    "polyol_mass_g",
    "diisocyanate_mass_g",
    "dmpa_mass_g",
    "chain_extender_mass_g",
    "neutralizer_mass_g",
    "water_mass_g",
    "nco_oh_ratio",
    "neutralization_degree_pct",
    "prepolymer_temperature_c",
    "dispersion_speed_rpm",
    "drying_temperature_c",
    "activation_temperature_c",
    "bonding_pressure_mpa",
    "solid_content_pct",
    "ph",
    "viscosity_value",
    "viscosity_mpas",
    "dry_peel_value",
    "dry_peel_n_15mm",
    "wet_peel_value",
    "wet_peel_n_15mm",
    "standard_deviation",
}
ALIASES: dict[str, set[str]] = {
    "experiment_id": {"experimentid", "experiment", "expid", "实验编号", "实验id"},
    "experiment_date": {"experimentdate", "date", "实验日期"},
    "formulation_family": {"formulationfamily", "family", "配方系列"},
    "substrate_a": {"substratea", "substrate1", "基材a"},
    "substrate_b": {"substrateb", "substrate2", "基材b"},
    "operator": {"operator", "chemist", "操作员"},
    "polyol_name": {"polyolname", "polyol", "多元醇"},
    "polyol_mass_g": {"polyolmassg", "polyolmass", "多元醇质量g"},
    "diisocyanate_name": {"diisocyanatename", "diisocyanate", "异氰酸酯"},
    "diisocyanate_mass_g": {
        "diisocyanatemassg",
        "diisocyanatemass",
        "异氰酸酯质量g",
    },
    "nco_oh_ratio": {"ncoohratio", "ncooh", "ncooh比"},
    "solid_content_pct": {"solidcontentpct", "solidcontent", "固含量"},
    "viscosity_value": {"viscosityvalue", "viscosity", "粘度"},
    "viscosity_unit": {"viscosityunit", "粘度单位"},
    "dry_peel_value": {"drypeelvalue", "drypeel", "干剥离"},
    "dry_peel_unit": {"drypeelunit", "干剥离单位"},
    "wet_peel_value": {"wetpeelvalue", "wetpeel", "湿剥离"},
    "wet_peel_unit": {"wetpeelunit", "湿剥离单位"},
    "test_standard": {"teststandard", "测试标准", "测试方法"},
}


@dataclass(frozen=True)
class ParsedTable:
    """Headers and source rows parsed without semantic modification."""

    columns: list[str]
    rows: list[dict[str, Any]]


class _Ingredient(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    name: str = Field(min_length=1, max_length=150)
    role: ComponentRole
    amount: float = Field(strict=True, ge=0, allow_inf_nan=False)
    unit: Literal["g", "kg", "mg", "mL", "L"]
    expanded_name: str | None = Field(default=None, min_length=1)
    supplier_grade: str | None = Field(default=None, min_length=1, max_length=100)
    mn_g_mol: float | None = Field(default=None, strict=True, gt=0, allow_inf_nan=False)


_INGREDIENTS = TypeAdapter(list[_Ingredient])
_GRAMS = {"g": 1.0, "mg": 0.001, "kg": 1000.0}
_MILLILITRES = {"mL": 1.0, "L": 1000.0}


def _parse_ingredients(mapped: dict[str, Any]) -> list[dict[str, Any]]:
    legacy = set(COMPONENT_MASS_FIELDS) | {"polyol_name", "diisocyanate_name"}
    if legacy.intersection(mapped):
        raise ValueError("Use either components_json or the individual ingredient columns per row.")
    try:
        ingredients = _INGREDIENTS.validate_json(mapped["components_json"])
    except ValidationError as exc:
        raise ValueError(str(exc.errors(include_url=False, include_input=False))) from exc
    if not ingredients:
        raise ValueError("components_json must contain at least one ingredient.")
    seen = set()
    for item in ingredients:
        key = (item.name.casefold(), item.role)
        if key in seen:
            raise ValueError(f"Duplicate ingredient {item.name!r} with role {item.role}.")
        seen.add(key)
        factor = (_GRAMS | _MILLILITRES)[item.unit]
        if not math.isfinite(item.amount * factor):
            raise ValueError("Ingredient amount exceeds the normalized unit range.")
    return [item.model_dump(mode="json", exclude_none=True) for item in ingredients]


def preview_experiment_import(
    *,
    content: bytes,
    filename: str,
    custom_mapping: dict[str, str],
    repository: ExperimentRepository,
    settings: Settings,
) -> ImportPreviewResponse:
    """Parse, map, normalize, and validate without writing any record."""

    _validate_upload(content, filename, settings.max_upload_size_mb)
    table = parse_tabular_file(content, filename)
    detected_mapping = detect_column_mapping(table.columns)
    mapping = _merge_and_validate_mapping(
        source_columns=table.columns,
        detected=detected_mapping,
        custom=custom_mapping,
    )

    previews: list[ImportRowPreview] = []
    seen_ids: set[str] = set()
    for row_number, source_row in enumerate(table.rows, start=2):
        normalized, issues = _normalize_row(source_row, mapping, row_number)
        issues.extend(
            validate_import_row(
                normalized,
                row_number=row_number,
                mass_balance_min=settings.mass_balance_warning_min_pct,
                mass_balance_max=settings.mass_balance_warning_max_pct,
            )
        )
        experiment_id = _text_or_none(normalized.get("experiment_id"))
        if experiment_id:
            if experiment_id in seen_ids:
                issues.append(
                    _issue(
                        row_number,
                        experiment_id,
                        "experiment_id",
                        "warning",
                        "duplicate_id_in_file",
                        "Experiment ID is repeated in this upload; later rows will be skipped.",
                        experiment_id,
                    )
                )
            elif repository.exists(experiment_id):
                issues.append(
                    _issue(
                        row_number,
                        experiment_id,
                        "experiment_id",
                        "warning",
                        "duplicate_id_in_database",
                        "Experiment ID already exists and will not be overwritten.",
                        experiment_id,
                    )
                )
            seen_ids.add(experiment_id)

        if any(issue.severity == "error" for issue in issues):
            normalized["data_quality_status"] = "error"
        elif issues:
            normalized["data_quality_status"] = "warning"
        else:
            normalized["data_quality_status"] = "valid"
        previews.append(
            ImportRowPreview(
                row_number=row_number,
                experiment_id=experiment_id,
                normalized_data=normalized,
                issues=issues,
                can_import=not any(issue.severity == "error" for issue in issues),
            )
        )

    warning_count = sum(
        issue.severity == "warning" for preview in previews for issue in preview.issues
    )
    error_count = sum(issue.severity == "error" for preview in previews for issue in preview.issues)
    valid_rows = sum(preview.can_import for preview in previews)
    return ImportPreviewResponse(
        filename=Path(filename).name,
        source_columns=table.columns,
        canonical_fields=list(CANONICAL_FIELDS),
        detected_mapping=mapping,
        total_rows=len(previews),
        valid_rows=valid_rows,
        warning_count=warning_count,
        error_count=error_count,
        ready_to_import=bool(previews) and error_count == 0,
        rows=previews,
    )


def commit_experiment_import(
    *,
    content: bytes,
    filename: str,
    custom_mapping: dict[str, str],
    repository: ExperimentRepository,
    settings: Settings,
) -> ImportCommitResponse:
    """Persist a reviewed upload only when its preview has no errors."""

    preview = preview_experiment_import(
        content=content,
        filename=filename,
        custom_mapping=custom_mapping,
        repository=repository,
        settings=settings,
    )
    all_issues = [issue for row in preview.rows for issue in row.issues]
    if not preview.ready_to_import:
        return ImportCommitResponse(
            filename=preview.filename,
            total_rows=preview.total_rows,
            inserted=0,
            skipped=preview.total_rows,
            error_count=preview.error_count,
            message="Import blocked: correct all errors and preview the file again.",
            issues=all_issues,
        )

    insertable_rows = [
        row
        for row in preview.rows
        if row.experiment_id and not repository.exists(row.experiment_id)
    ]
    if not insertable_rows:
        return ImportCommitResponse(
            filename=preview.filename,
            total_rows=preview.total_rows,
            inserted=0,
            skipped=preview.total_rows,
            error_count=0,
            message="No records inserted: all experiment IDs already exist.",
            issues=all_issues,
        )

    source_id = _store_upload(content, filename, settings.upload_dir)
    inserted = 0
    skipped = 0
    for row in preview.rows:
        experiment_id = row.experiment_id
        if not experiment_id or repository.exists(experiment_id):
            skipped += 1
            continue
        repository.add(
            build_import_bundle(
                row.normalized_data,
                filename=preview.filename,
                source_id=source_id,
                row_number=row.row_number,
            )
        )
        inserted += 1
    return ImportCommitResponse(
        filename=preview.filename,
        total_rows=preview.total_rows,
        inserted=inserted,
        skipped=skipped,
        error_count=0,
        message=f"Import complete: inserted {inserted}, skipped {skipped}.",
        issues=all_issues,
    )


def parse_tabular_file(content: bytes, filename: str) -> ParsedTable:
    """Parse CSV or XLSX bytes while preserving source values."""

    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            decoded = content.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise ImportFileError("CSV files must use UTF-8 encoding.") from exc
        reader = csv.DictReader(io.StringIO(decoded))
        if not reader.fieldnames:
            raise ImportFileError("The CSV file has no header row.")
        columns = [str(column).strip() for column in reader.fieldnames]
        if any(not column for column in columns) or len(columns) != len(set(columns)):
            raise ImportFileError("CSV headers must be non-empty and unique.")
        rows = [
            {
                column: row.get(original)
                for column, original in zip(columns, reader.fieldnames, strict=True)
            }
            for row in reader
            if any(value not in {None, ""} for value in row.values())
        ]
        return ParsedTable(columns=columns, rows=rows)

    if suffix == ".xlsx":
        try:
            workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        except Exception as exc:
            raise ImportFileError("The XLSX workbook could not be read.") from exc
        worksheet = workbook.active
        if worksheet is None:
            workbook.close()
            raise ImportFileError("The XLSX workbook has no active worksheet.")
        values = worksheet.iter_rows(values_only=True)
        header_row = next(values, None)
        if header_row is None:
            raise ImportFileError("The XLSX workbook is empty.")
        columns = [str(value).strip() if value is not None else "" for value in header_row]
        if any(not column for column in columns) or len(columns) != len(set(columns)):
            raise ImportFileError("XLSX headers must be non-empty and unique.")
        rows = [
            dict(zip(columns, row, strict=True))
            for row in values
            if any(value not in {None, ""} for value in row)
        ]
        workbook.close()
        return ParsedTable(columns=columns, rows=rows)

    raise ImportFileError("Only .csv and .xlsx experiment files are supported.")


def detect_column_mapping(source_columns: list[str]) -> dict[str, str]:
    """Suggest exact or known-alias mappings without guessing fuzzy matches."""

    aliases = {
        _normalize_header(alias): canonical
        for canonical in CANONICAL_FIELDS
        for alias in {*ALIASES.get(canonical, set()), canonical}
    }
    mapping: dict[str, str] = {}
    used_targets: set[str] = set()
    for source in source_columns:
        target = aliases.get(_normalize_header(source))
        if target and target not in used_targets:
            mapping[source] = target
            used_targets.add(target)
    return mapping


def parse_mapping_json(mapping_json: str | None) -> dict[str, str]:
    """Parse a JSON object supplied by multipart forms."""

    if not mapping_json:
        return {}
    try:
        value = json.loads(mapping_json)
    except json.JSONDecodeError as exc:
        raise ImportFileError("column_mapping must be valid JSON.") from exc
    if not isinstance(value, dict) or not all(
        isinstance(key, str) and isinstance(item, str) for key, item in value.items()
    ):
        raise ImportFileError("column_mapping must be a JSON object of string pairs.")
    return value


def _normalize_row(
    source_row: dict[str, Any],
    mapping: dict[str, str],
    row_number: int,
) -> tuple[dict[str, Any], list[ImportIssue]]:
    mapped = {
        target: source_row.get(source)
        for source, target in mapping.items()
        if target and not _is_blank(source_row.get(source))
    }
    normalized: dict[str, Any] = {}
    issues: list[ImportIssue] = []
    experiment_id = _text_or_none(mapped.get("experiment_id"))

    if "components_json" in mapped:
        try:
            normalized["components_json"] = _parse_ingredients(mapped)
        except ValueError as exc:
            issues.append(
                _issue(
                    row_number,
                    experiment_id,
                    "components_json",
                    "error",
                    "invalid_components",
                    str(exc),
                    None,
                )
            )

    for field in TEXT_FIELDS:
        if field in mapped:
            normalized[field] = str(mapped[field]).strip()

    if "experiment_date" in mapped:
        try:
            normalized["experiment_date"] = _parse_date(mapped["experiment_date"]).isoformat()
        except ValueError:
            issues.append(
                _issue(
                    row_number,
                    experiment_id,
                    "experiment_date",
                    "error",
                    "invalid_date",
                    "Date must be an ISO date or an Excel date cell.",
                    _source_scalar(mapped["experiment_date"]),
                )
            )

    for field in FLOAT_FIELDS:
        if field not in mapped:
            continue
        try:
            normalized[field] = _parse_float(mapped[field])
        except ValueError:
            issues.append(
                _issue(
                    row_number,
                    experiment_id,
                    field,
                    "error",
                    "invalid_number",
                    f"'{field}' must be numeric.",
                    _source_scalar(mapped[field]),
                )
            )
    if "replicate_count" in mapped:
        try:
            normalized["replicate_count"] = int(_parse_float(mapped["replicate_count"]))
        except ValueError:
            issues.append(
                _issue(
                    row_number,
                    experiment_id,
                    "replicate_count",
                    "error",
                    "invalid_integer",
                    "Replicate count must be an integer.",
                    _source_scalar(mapped["replicate_count"]),
                )
            )

    _normalize_measured_field(
        normalized,
        issues,
        row_number=row_number,
        experiment_id=experiment_id,
        source_value_field="viscosity_value",
        source_unit_field="viscosity_unit",
        target_field="viscosity_mpas",
        measurement_type="viscosity_mpas",
    )
    _normalize_measured_field(
        normalized,
        issues,
        row_number=row_number,
        experiment_id=experiment_id,
        source_value_field="dry_peel_value",
        source_unit_field="dry_peel_unit",
        target_field="dry_peel_n_15mm",
        measurement_type="peel_n_15mm",
    )
    _normalize_measured_field(
        normalized,
        issues,
        row_number=row_number,
        experiment_id=experiment_id,
        source_value_field="wet_peel_value",
        source_unit_field="wet_peel_unit",
        target_field="wet_peel_n_15mm",
        measurement_type="peel_n_15mm",
    )
    return normalized, issues


def _normalize_measured_field(
    normalized: dict[str, Any],
    issues: list[ImportIssue],
    *,
    row_number: int,
    experiment_id: str | None,
    source_value_field: str,
    source_unit_field: str,
    target_field: str,
    measurement_type: str,
) -> None:
    if source_value_field not in normalized or target_field in normalized:
        return
    source_value = normalized[source_value_field]
    unit = _text_or_none(normalized.get(source_unit_field))
    if unit is None:
        issues.append(
            _issue(
                row_number,
                experiment_id,
                source_unit_field,
                "warning",
                "missing_unit",
                f"Unit is missing; '{source_value_field}' is preserved but not normalized.",
                None,
            )
        )
        return
    try:
        result = normalize_unit(float(source_value), unit, measurement_type)
    except ValueError as exc:
        issues.append(
            _issue(
                row_number,
                experiment_id,
                source_unit_field,
                "error",
                "unsupported_unit",
                str(exc),
                unit,
            )
        )
        return
    normalized[target_field] = round(result.value, 6)
    if result.converted:
        issues.append(
            ImportIssue(
                row_number=row_number,
                experiment_id=experiment_id,
                field=target_field,
                severity="warning",
                code="unit_normalized",
                message=(
                    f"Converted {source_value} {unit} to {result.value:g} {result.canonical_unit}."
                ),
                source_value=float(source_value),
                normalized_value=round(result.value, 6),
            )
        )


def build_import_bundle(
    data: dict[str, Any],
    *,
    filename: str,
    source_id: str,
    row_number: int,
) -> ExperimentBundle:
    experiment_id = str(data["experiment_id"])
    component_specs = (
        ("polyol_name", "polyol_mass_g", "polyol", None),
        ("diisocyanate_name", "diisocyanate_mass_g", "diisocyanate", None),
        (None, "dmpa_mass_g", "internal_emulsifier", "DMPA"),
        (None, "chain_extender_mass_g", "chain_extender", "Chain extender"),
        (None, "neutralizer_mass_g", "neutralizer", "Neutralizer"),
        (None, "water_mass_g", "water", "Water"),
    )
    total_mass = sum(
        float(data[mass_field])
        for _, mass_field, _, _ in component_specs
        if isinstance(data.get(mass_field), int | float)
    )
    solid_mass = sum(
        float(data[mass_field])
        for _, mass_field, role, _ in component_specs
        if role != "water" and isinstance(data.get(mass_field), int | float)
    )
    components: list[FormulationComponent] = []
    reported_amounts: list[ImportedComponentAmount] = []
    for name_field, mass_field, role, default_name in component_specs:
        mass_value = data.get(mass_field)
        if not isinstance(mass_value, int | float):
            continue
        name = _text_or_none(data.get(name_field)) if name_field else default_name
        if not name:
            name = f"Unspecified {role}"
        components.append(
            FormulationComponent(
                experiment_id=experiment_id,
                component_name=name,
                component_role=role,
                mass_g=float(mass_value),
                solids_mass_g=0.0 if role == "water" else float(mass_value),
                wt_pct_total=float(mass_value) / total_mass * 100 if total_mass else None,
                wt_pct_solids=(
                    0.0
                    if role == "water"
                    else float(mass_value) / solid_mass * 100
                    if solid_mass
                    else None
                ),
            )
        )

    if "components_json" in data:
        for ingredient in _INGREDIENTS.validate_python(data["components_json"]):
            identity = resolve_material_identity(
                ingredient.name, expanded_name=ingredient.expanded_name
            )
            quantities = _GRAMS if ingredient.unit in _GRAMS else _MILLILITRES
            quantity = ingredient.amount * quantities[ingredient.unit]
            components.append(
                FormulationComponent(
                    experiment_id=experiment_id,
                    component_name=ingredient.name,
                    component_role=ingredient.role.value,
                    mass_g=quantity if ingredient.unit in _GRAMS else None,
                    supplier_grade=ingredient.supplier_grade,
                    smiles=identity.smiles,
                )
            )
            reported_amounts.append(
                ImportedComponentAmount(
                    experiment_id=experiment_id,
                    component_name=ingredient.name,
                    component_role=ingredient.role.value,
                    reported_amount=ingredient.amount,
                    reported_unit=ingredient.unit,
                    volume_ml=quantity if ingredient.unit in _MILLILITRES else None,
                    expanded_name=ingredient.expanded_name,
                    mn_g_mol=ingredient.mn_g_mol,
                )
            )

    experiment = Experiment(
        experiment_id=experiment_id,
        experiment_date=(
            date.fromisoformat(str(data["experiment_date"]))
            if data.get("experiment_date")
            else None
        ),
        formulation_family=_text_or_none(data.get("formulation_family")),
        substrate_a=_text_or_none(data.get("substrate_a")),
        substrate_b=_text_or_none(data.get("substrate_b")),
        operator=_text_or_none(data.get("operator")),
        source_type="file_import",
        source_id=source_id,
        notes=_text_or_none(data.get("notes")),
        data_quality_status=str(data["data_quality_status"]),
    )
    process = ProcessConditions(
        experiment_id=experiment_id,
        nco_oh_ratio=_float_or_none(data.get("nco_oh_ratio")),
        prepolymer_temperature_c=_float_or_none(data.get("prepolymer_temperature_c")),
        neutralization_degree_pct=_float_or_none(data.get("neutralization_degree_pct")),
        dispersion_speed_rpm=_float_or_none(data.get("dispersion_speed_rpm")),
        drying_temperature_c=_float_or_none(data.get("drying_temperature_c")),
        activation_temperature_c=_float_or_none(data.get("activation_temperature_c")),
        bonding_pressure_mpa=_float_or_none(data.get("bonding_pressure_mpa")),
    )
    results = CharacterizationResult(
        experiment_id=experiment_id,
        solid_content_pct=_float_or_none(data.get("solid_content_pct")),
        ph=_float_or_none(data.get("ph")),
        viscosity_mpas=_float_or_none(data.get("viscosity_mpas")),
        dry_peel_n_15mm=_float_or_none(data.get("dry_peel_n_15mm")),
        wet_peel_n_15mm=_float_or_none(data.get("wet_peel_n_15mm")),
        failure_mode=_text_or_none(data.get("failure_mode")),
        test_standard=_text_or_none(data.get("test_standard")),
        replicate_count=(
            int(data["replicate_count"])
            if isinstance(data.get("replicate_count"), int | float)
            else None
        ),
        standard_deviation=_float_or_none(data.get("standard_deviation")),
    )
    provenance = ProvenanceRecord(
        record_id=f"PROV-{source_id[:12]}-{experiment_id}"[:100],
        experiment_id=experiment_id,
        source_document=filename,
        source_text=f"Imported from row {row_number}; source values retained in upload.",
        extraction_method="tabular_import",
        extraction_confidence=1.0,
    )
    return ExperimentBundle(
        experiment=experiment,
        components=components,
        process_conditions=process,
        characterization_results=results,
        provenance=provenance,
        reported_amounts=tuple(reported_amounts),
    )


def _merge_and_validate_mapping(
    *,
    source_columns: list[str],
    detected: dict[str, str],
    custom: dict[str, str],
) -> dict[str, str]:
    unknown_sources = set(custom) - set(source_columns)
    unknown_targets = {
        value for value in custom.values() if value and value not in CANONICAL_FIELDS
    }
    if unknown_sources:
        raise ImportFileError(f"Unknown source columns: {sorted(unknown_sources)}.")
    if unknown_targets:
        raise ImportFileError(f"Unknown canonical fields: {sorted(unknown_targets)}.")
    merged = {**detected, **custom}
    merged = {key: value for key, value in merged.items() if value}
    targets = list(merged.values())
    if len(targets) != len(set(targets)):
        raise ImportFileError("Each canonical field may be mapped only once.")
    return merged


def _validate_upload(content: bytes, filename: str, max_size_mb: int) -> None:
    if not content:
        raise ImportFileError("The uploaded file is empty.")
    if len(content) > max_size_mb * 1024 * 1024:
        raise ImportFileError(f"The uploaded file exceeds the {max_size_mb} MB limit.")
    if Path(filename).suffix.lower() not in {".csv", ".xlsx"}:
        raise ImportFileError("Only .csv and .xlsx experiment files are supported.")


def _store_upload(content: bytes, filename: str, upload_dir: Path) -> str:
    digest = hashlib.sha256(content).hexdigest()
    safe_name = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(filename).name)
    source_id = f"{digest[:16]}_{safe_name}"
    upload_dir.mkdir(parents=True, exist_ok=True)
    (upload_dir / source_id).write_bytes(content)
    return source_id


def _parse_float(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, int | float):
        return float(value)
    text = str(value).strip().replace(",", "")
    if not text:
        raise ValueError
    return float(text)


def _parse_date(value: Any) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    return date.fromisoformat(str(value).strip())


def _normalize_header(value: str) -> str:
    return "".join(character.lower() for character in value if character.isalnum())


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _text_or_none(value: object) -> str | None:
    return str(value).strip() if not _is_blank(value) else None


def _float_or_none(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else None


def _source_scalar(value: object) -> str | float | int | None:
    if value is None or isinstance(value, str | float | int):
        return value
    return str(value)


def _issue(
    row_number: int,
    experiment_id: str | None,
    field: str | None,
    severity: Literal["warning", "error"],
    code: str,
    message: str,
    source_value: str | float | int | None,
) -> ImportIssue:
    return ImportIssue(
        row_number=row_number,
        experiment_id=experiment_id,
        field=field,
        severity=severity,
        code=code,
        message=message,
        source_value=source_value,
    )
