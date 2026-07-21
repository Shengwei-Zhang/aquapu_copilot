"""Compatibility CLI for pilot review-workbook validation."""

import argparse
import csv
from pathlib import Path

from backend.core.config import get_settings
from backend.services.literature.human_review import (
    HumanReviewService,
)
from backend.services.literature.human_review_v311 import (
    validate_review_workbook as _validate_review_workbook,
)

validate_review_workbook = _validate_review_workbook


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workbook",
        type=Path,
        default=settings.review_path(settings.pilot_review_template_name),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=settings.evaluation_path(
            settings.review_workbook_validation_name
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = HumanReviewService(get_settings()).validate(args.workbook)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"validation_report={args.output}")
    return 0 if all(row["passed"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
