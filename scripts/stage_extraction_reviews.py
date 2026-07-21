"""Load JSON review artifacts into queryable SQLite review tables."""

import argparse
from pathlib import Path

from sqlmodel import Session

from backend.core.database import get_engine, init_db
from backend.domain.extraction_schemas import (
    LiteratureExperimentExtraction,
    LiteratureMetadataExtraction,
)
from backend.repositories.extraction_review_repository import (
    ExtractionReviewRepository,
)
from backend.services.extraction_review_service import (
    stage_experiment_artifact,
    stage_metadata_artifact,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-dir", type=Path, default=Path("data/review/metadata"))
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path("data/review/experiments"),
    )
    args = parser.parse_args()
    init_db()
    metadata_count = 0
    experiment_count = 0
    with Session(get_engine()) as session:
        repository = ExtractionReviewRepository(session)
        for path in sorted(args.metadata_dir.glob("*.json")):
            if path.name.endswith("failures.json"):
                continue
            stage_metadata_artifact(
                LiteratureMetadataExtraction.model_validate_json(path.read_text(encoding="utf-8")),
                repository,
            )
            metadata_count += 1
        for path in sorted(args.experiment_dir.glob("*/merged_experiments.json")):
            import json

            experiments = [
                LiteratureExperimentExtraction.model_validate(item)
                for item in json.loads(path.read_text(encoding="utf-8"))
            ]
            experiment_count += len(stage_experiment_artifact(path, experiments, repository))
    print(f"Staged metadata={metadata_count}, experiments={experiment_count}.")


if __name__ == "__main__":
    main()
