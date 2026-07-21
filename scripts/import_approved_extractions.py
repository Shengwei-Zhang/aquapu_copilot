"""Transactionally import only explicitly approved literature extractions."""

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.core.database import get_engine, init_db
from backend.domain.extraction_schemas import LiteratureExperimentExtraction
from backend.domain.models import (
    CharacterizationResult,
    Experiment,
    FieldExtractionRecord,
    FormulationComponent,
    ProcessConditions,
    ProvenanceRecord,
)
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import load_experiment_artifact

APPROVED_STATUSES = {"approved", "modified"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--status", choices=sorted(APPROVED_STATUSES), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    del args.input  # Artifacts are resolved from staged, queryable review records.
    init_db()
    imported = 0
    skipped = 0
    with Session(get_engine()) as session:
        review_repository = ExtractionReviewRepository(session)
        experiment_repository = ExperimentRepository(session)
        records = review_repository.experiment_records(status=args.status)
        bundles = []
        for record in records:
            experiment_id = _experiment_id(
                record.document_id,
                record.source_experiment_id,
                record.extraction_id,
            )
            if experiment_repository.exists(experiment_id):
                skipped += 1
                continue
            fields = review_repository.fields_for_extraction(record.extraction_id)
            if any(field.review_status not in APPROVED_STATUSES for field in fields):
                skipped += 1
                continue
            artifact = load_experiment_artifact(record)
            bundles.append(
                _build_records(
                    experiment_id,
                    record.document_id,
                    record.reviewed_by,
                    record.reviewed_at,
                    artifact,
                    fields,
                )
            )
        print(
            f"Approved candidates={len(records)}, importable={len(bundles)}, "
            f"skipped={skipped}, dry_run={args.dry_run}"
        )
        if args.dry_run:
            return
        try:
            for bundle in bundles:
                for item in bundle:
                    if isinstance(item, list):
                        session.add_all(item)
                    else:
                        session.add(item)
            session.commit()
            imported = len(bundles)
        except Exception:
            session.rollback()
            raise
    print(f"Imported {imported} approved experiments.")


def _build_records(
    experiment_id: str,
    document_id: str,
    reviewed_by: str | None,
    reviewed_at: datetime | None,
    artifact: LiteratureExperimentExtraction,
    fields: Sequence[FieldExtractionRecord],
) -> tuple[
    Experiment,
    list[FormulationComponent],
    ProcessConditions,
    CharacterizationResult,
    list[ProvenanceRecord],
]:
    extraction = artifact
    typed_fields = list(fields)
    values = {
        field.field_path: _decoded(field.normalized_value_json)
        for field in typed_fields
        if field.status == "extracted" and field.review_status in APPROVED_STATUSES
    }
    experiment = Experiment(
        experiment_id=experiment_id,
        formulation_family=_string(values.get("formulation_family")),
        substrate_a=_string(values.get("substrate_a")),
        substrate_b=_string(values.get("substrate_b")),
        source_type="reviewed_literature_extraction",
        source_id=document_id,
        notes="Imported from explicitly reviewed literature extraction.",
        data_quality_status="warning",
    )
    components = []
    for index, component in enumerate(extraction.components):
        components.append(
            FormulationComponent(
                experiment_id=experiment_id,
                component_name=component.name_normalized or component.name_raw,
                component_role=component.role.value,
                mass_g=_float(values.get(f"components.{index}.mass")),
                wt_pct_total=_float(values.get(f"components.{index}.mass_fraction")),
                equivalent_weight=_float(values.get(f"components.{index}.equivalent_weight")),
                supplier_grade=_string(values.get(f"components.{index}.supplier_grade")),
            )
        )
    process_values = {
        name: _float(value)
        for path, value in values.items()
        if path.startswith("process_conditions.")
        and (name := path.split(".", 1)[1]) in ProcessConditions.model_fields
    }
    characterization_values = {
        name: value
        for path, value in values.items()
        if path.startswith("characterization_results.")
        and (name := path.split(".", 1)[1]) in CharacterizationResult.model_fields
    }
    if "test_standard" in values:
        characterization_values["test_standard"] = values["test_standard"]
    process = ProcessConditions(experiment_id=experiment_id, **process_values)
    characterization = CharacterizationResult(
        experiment_id=experiment_id,
        **characterization_values,
    )
    provenance = [
        ProvenanceRecord(
            record_id=f"PROV-{hashlib.sha256(field.field_id.encode()).hexdigest()[:24]}",
            experiment_id=experiment_id,
            source_document=document_id,
            page_number=field.page_number,
            source_text=field.source_quote,
            extraction_method=(
                f"{field.extraction_method}+manually_reviewed"
                if field.review_status == "modified"
                else field.extraction_method
            ),
            extraction_confidence=field.confidence,
            reviewed_by=reviewed_by,
            reviewed_at=reviewed_at,
        )
        for field in typed_fields
        if field.status == "extracted" and field.review_status in APPROVED_STATUSES
    ]
    return experiment, components, process, characterization, provenance


def _experiment_id(document_id: str, source_id: str | None, fallback: str) -> str:
    digest = hashlib.sha256(f"{document_id}|{source_id or fallback}".encode()).hexdigest()[:16]
    return f"LIT-{digest.upper()}"


def _decoded(value: str | None) -> Any:
    return None if value is None else json.loads(value)


def _float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _string(value: object) -> str | None:
    return value if isinstance(value, str) else None


if __name__ == "__main__":
    main()
