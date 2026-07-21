"""Compatibility CLI for appending pilot human-review logs."""

import argparse
from pathlib import Path

from backend.core.config import get_settings
from backend.services.literature.human_review import (
    HumanReviewService,
    sync_human_review_log,
)

append_review_log = sync_human_review_log


def parse_args() -> argparse.Namespace:
    settings = get_settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workbook",
        type=Path,
        default=settings.review_path(settings.pilot_review_in_progress_name),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    appended = HumanReviewService(get_settings()).sync_log(args.workbook)
    print(f"appended_review_log_rows={appended}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
