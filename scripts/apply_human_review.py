"""Compatibility CLI for applying pilot human-review decisions."""

import argparse
from pathlib import Path

from backend.core.config import get_settings
from backend.services.literature.human_review import (
    HumanReviewService,
)
from backend.services.literature.human_review_v311 import (
    apply_human_review as _apply_human_review,
)

apply_human_review = _apply_human_review


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--review-workbook",
        type=Path,
        default=settings.review_path(settings.pilot_review_in_progress_name),
    )
    parser.add_argument(
        "--source-workbook",
        type=Path,
        default=settings.review_path(settings.pilot_extraction_workbook_name),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.review_path(settings.pilot_review_approved_name),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    backup = HumanReviewService(get_settings()).apply(
        review_workbook=args.review_workbook,
        source_workbook=args.source_workbook,
        output=args.output,
    )
    print(f"output={args.output}")
    print(f"backup={backup}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
