"""Import GPT-5.6-reviewed real-literature experiments into the Demo database."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.core.database import get_engine, init_db
from backend.domain.extraction_schemas import LiteratureExperimentExtraction
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.literature_experiment_mapper import (
    build_reviewed_literature_bundle,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HANDOFF = PROJECT_ROOT / "data/evaluation/gpt56_review_handoff.csv"
DEFAULT_REPORT = PROJECT_ROOT / "data/evaluation/gpt56_database_import_report.json"
MIXED_SAMPLE_ALLOWLIST = {
    "LIT-EF260825E03E": {"EWPU-3", "CWPU-3"},
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--handoff", type=Path, default=DEFAULT_HANDOFF)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    report = import_batch(args.handoff, dry_run=args.dry_run)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report["summary"], ensure_ascii=False))
    return 0


def import_batch(handoff_path: Path, *, dry_run: bool) -> dict[str, Any]:
    init_db()
    rows = list(csv.DictReader(handoff_path.open(encoding="utf-8")))
    documents: list[dict[str, Any]] = []
    summary = {
        "documents": len(rows),
        "candidates": 0,
        "imported": 0,
        "existing": 0,
        "skipped_without_sample_id": 0,
        "skipped_by_review_tier": 0,
        "dry_run": dry_run,
    }
    with Session(get_engine()) as session:
        repository = ExperimentRepository(session)
        for row in rows:
            result = _import_document(row, repository, dry_run=dry_run)
            documents.append(result)
            for key in summary:
                if key in result and isinstance(result[key], int):
                    summary[key] += result[key]
    return {"summary": summary, "documents": documents}


def _import_document(
    handoff: dict[str, str],
    repository: ExperimentRepository,
    *,
    dry_run: bool,
) -> dict[str, Any]:
    document_id = handoff["document_id"]
    review_tier = handoff["gpt56_review_status"]
    result: dict[str, Any] = {
        "document_id": document_id,
        "review_tier": review_tier,
        "candidates": 0,
        "imported": 0,
        "existing": 0,
        "skipped_without_sample_id": 0,
        "skipped_by_review_tier": 0,
        "experiment_ids": [],
    }
    if review_tier.startswith(("rag_only", "rejected")):
        result["skipped_by_review_tier"] = 1
        return result
    path = (
        PROJECT_ROOT
        / "data/review/heterogeneous_batch_1"
        / document_id
        / "gpt56/reviewed_experiments.json"
    )
    extractions = [
        LiteratureExperimentExtraction.model_validate(item)
        for item in json.loads(path.read_text(encoding="utf-8"))
    ]
    result["candidates"] = len(extractions)
    allowed_samples = MIXED_SAMPLE_ALLOWLIST.get(document_id)
    for extraction in extractions:
        sample_id = _sample_id(extraction)
        if allowed_samples is not None and sample_id not in allowed_samples:
            result["skipped_by_review_tier"] += 1
            continue
        bundle = build_reviewed_literature_bundle(
            extraction,
            review_tier=review_tier,
        )
        if bundle is None:
            result["skipped_without_sample_id"] += 1
            continue
        experiment_id = bundle.experiment.experiment_id
        result["experiment_ids"].append(experiment_id)
        if repository.exists(experiment_id):
            result["existing"] += 1
            continue
        if not dry_run:
            repository.add(bundle)
        result["imported"] += 1
    return result


def _sample_id(extraction: LiteratureExperimentExtraction) -> str | None:
    field = extraction.source_experiment_id
    value = field.normalized_value if field.normalized_value is not None else field.raw_value
    return str(value) if value is not None else None


if __name__ == "__main__":
    raise SystemExit(main())
