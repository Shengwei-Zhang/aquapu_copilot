"""Stage extraction artifacts and record explicit human review decisions."""

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from backend.core.config import Settings, get_settings
from backend.domain.extraction_schemas import (
    ExtractedField,
    LiteratureExperimentExtraction,
    LiteratureMetadataExtraction,
    ReviewStatus,
)
from backend.domain.models import (
    DocumentMetadataExtractionRecord,
    ExtractionReviewRecord,
    FieldExtractionRecord,
    LiteratureExperimentExtractionRecord,
)
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)

METADATA_FIELDS = (
    "title",
    "authors",
    "year",
    "language",
    "document_type",
    "journal_or_university",
    "doi",
    "abstract",
    "keywords",
    "research_topic",
    "polymer_system",
    "substrate_types",
    "target_properties",
)


def stage_metadata_artifact(
    artifact: LiteratureMetadataExtraction,
    repository: ExtractionReviewRepository,
) -> None:
    """Persist field-level metadata without updating the corpus manifest."""

    records = []
    for name in METADATA_FIELDS:
        field = getattr(artifact, name)
        records.append(
            DocumentMetadataExtractionRecord(
                extraction_id=f"{artifact.document_id}:metadata:{name}",
                document_id=artifact.document_id,
                field_name=name,
                raw_value_json=_json_value(field.raw_value),
                normalized_value_json=_json_value(field.normalized_value),
                status=field.status.value,
                confidence=field.confidence,
                source_quote=field.source_quote,
                page_number=field.page_number,
                table_id=field.table_id,
                extraction_method=field.extraction_method,
                review_status=ReviewStatus.PENDING.value,
            )
        )
    repository.upsert_metadata(records)


def stage_experiment_artifact(
    artifact_path: Path,
    experiments: list[LiteratureExperimentExtraction],
    repository: ExtractionReviewRepository,
) -> list[str]:
    """Persist queryable review records while retaining raw JSON as audit data."""

    created_at = datetime.now(UTC)
    experiment_records = []
    field_records = []
    extraction_ids = []
    for index, experiment in enumerate(experiments):
        extraction_id = _extraction_id(experiment, index)
        extraction_ids.append(extraction_id)
        experiment_records.append(
            LiteratureExperimentExtractionRecord(
                extraction_id=extraction_id,
                document_id=experiment.document_id,
                source_experiment_id=_text_value(
                    experiment.source_experiment_id.normalized_value
                    or experiment.source_experiment_id.raw_value
                ),
                experiment_name=_text_value(
                    experiment.experiment_name.normalized_value
                    or experiment.experiment_name.raw_value
                ),
                formulation_family=_text_value(
                    experiment.formulation_family.normalized_value
                    or experiment.formulation_family.raw_value
                ),
                overall_confidence=experiment.overall_confidence,
                review_status=ReviewStatus.PENDING.value,
                artifact_path=_portable_artifact_path(artifact_path),
                artifact_index=index,
                created_at=created_at,
            )
        )
        for path, field in _flatten_fields(experiment):
            field_records.append(
                FieldExtractionRecord(
                    field_id=_field_id(extraction_id, path),
                    extraction_id=extraction_id,
                    field_path=path,
                    raw_value_json=_json_value(field.raw_value),
                    normalized_value_json=_json_value(field.normalized_value),
                    raw_unit=field.raw_unit,
                    normalized_unit=field.normalized_unit,
                    status=field.status.value,
                    confidence=field.confidence,
                    source_quote=field.source_quote,
                    page_number=field.page_number,
                    table_id=field.table_id,
                    extraction_method=field.extraction_method,
                    review_status=ReviewStatus.PENDING.value,
                )
            )
    repository.upsert_experiments(experiment_records, field_records)
    return extraction_ids


def record_review(
    *,
    repository: ExtractionReviewRepository,
    extraction_id: str,
    status: ReviewStatus,
    reviewed_by: str,
    field_path: str | None = None,
    original_value: Any = None,
    reviewed_value: Any = None,
    notes: str | None = None,
) -> ExtractionReviewRecord:
    """Append a human decision; approval is never inferred from model confidence."""

    reviewed_at = datetime.now(UTC)
    review_id = hashlib.sha256(
        (
            f"{extraction_id}|{field_path}|{status.value}|{reviewed_by}|{reviewed_at.isoformat()}"
        ).encode()
    ).hexdigest()[:32]
    record = ExtractionReviewRecord(
        review_id=review_id,
        extraction_id=extraction_id,
        field_path=field_path,
        status=status.value,
        original_value_json=_json_value(original_value),
        reviewed_value_json=_json_value(reviewed_value),
        reviewed_by=reviewed_by,
        reviewed_at=reviewed_at,
        notes=notes,
    )
    repository.add_review(record)
    return record


def load_experiment_artifact(
    record: LiteratureExperimentExtractionRecord,
) -> LiteratureExperimentExtraction:
    path = resolve_experiment_artifact_path(
        record.artifact_path,
        document_id=record.document_id,
    )
    payload = json.loads(path.read_text(encoding="utf-8"))
    return LiteratureExperimentExtraction.model_validate(payload[record.artifact_index])


def resolve_experiment_artifact_path(
    stored_path: str,
    *,
    document_id: str,
    settings: Settings | None = None,
) -> Path:
    """Resolve review artifacts after a project or data directory is relocated."""

    runtime = settings or get_settings()
    original = Path(stored_path).expanduser()
    candidates: list[Path] = [original]
    if not original.is_absolute():
        candidates.extend((runtime.project_root / original, runtime.data_dir / original))
        if original.parts and original.parts[0] == "data":
            candidates.append(runtime.data_dir.joinpath(*original.parts[1:]))

    # Legacy databases may contain a workstation-specific absolute path. Only
    # rebase the suffix beneath its data directory; never trust arbitrary path
    # components outside that well-known boundary.
    parts = original.parts
    if "data" in parts:
        data_index = parts.index("data")
        candidates.append(runtime.data_dir.joinpath(*parts[data_index + 1 :]))
    candidates.append(
        runtime.experiment_review_dir / document_id / "merged_experiments.json"
    )

    checked: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in checked:
            continue
        checked.add(resolved)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"No deployed review artifact is available for document '{document_id}'."
    )


def _portable_artifact_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    project_root = get_settings().project_root
    try:
        return resolved.relative_to(project_root).as_posix()
    except ValueError:
        return resolved.as_posix()


def _flatten_fields(
    experiment: LiteratureExperimentExtraction,
) -> list[tuple[str, ExtractedField]]:
    fields = [
        ("source_experiment_id", experiment.source_experiment_id),
        ("experiment_name", experiment.experiment_name),
        ("formulation_family", experiment.formulation_family),
        ("substrate_a", experiment.substrate_a),
        ("substrate_b", experiment.substrate_b),
    ]
    fields.extend(
        (f"process_conditions.{name}", field)
        for name, field in experiment.process_conditions.items()
    )
    fields.extend(
        (f"characterization_results.{name}", field)
        for name, field in experiment.characterization_results.items()
    )
    fields.extend(
        (f"test_conditions.{name}", field) for name, field in experiment.test_conditions.items()
    )
    for index, component in enumerate(experiment.components):
        for name in (
            "mass",
            "mass_fraction",
            "molar_amount",
            "equivalent_weight",
            "supplier_grade",
        ):
            value = getattr(component, name)
            if value is not None:
                fields.append((f"components.{index}.{name}", value))
    return fields


def _extraction_id(
    experiment: LiteratureExperimentExtraction,
    index: int,
) -> str:
    source_id = _text_value(
        experiment.source_experiment_id.normalized_value
        or experiment.source_experiment_id.raw_value
    )
    payload = f"{experiment.document_id}|{source_id or index}"
    return f"LEX-{hashlib.sha256(payload.encode()).hexdigest()[:24]}"


def _field_id(extraction_id: str, path: str) -> str:
    digest = hashlib.sha256(f"{extraction_id}|{path}".encode()).hexdigest()[:24]
    return f"LFLD-{digest}"


def _json_value(value: Any) -> str | None:
    return None if value is None else json.dumps(value, ensure_ascii=False)


def _text_value(value: Any) -> str | None:
    return value if isinstance(value, str) else None
