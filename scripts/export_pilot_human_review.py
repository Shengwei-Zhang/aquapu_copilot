"""Export the explicit human-review workbook for the two pilots."""

import argparse
from pathlib import Path

from backend.core.config import Settings
from backend.services.literature.human_review import (
    HumanReviewService,
)
from backend.services.literature.reporting import (
    PilotReportingService,
)


def parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--documents",
        default=",".join(settings.pilot_document_ids),
    )
    parser.add_argument("--source", type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.review_path(settings.pilot_review_template_name),
    )
    parser.add_argument(
        "--review-granularity",
        choices=("core-unit",),
        default="core-unit",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    document_ids = set(args.documents.split(","))
    settings = Settings()
    if document_ids != set(settings.pilot_document_ids):
        raise SystemExit("Exactly the two pilot document IDs are required.")
    packages = PilotReportingService(settings).load_packages()
    HumanReviewService(settings).export(packages, args.output)
    print(f"review_workbook={args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
