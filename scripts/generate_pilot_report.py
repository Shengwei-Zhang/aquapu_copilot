"""Regenerate operational reports without re-extracting literature."""

import argparse
from pathlib import Path

from backend.core.config import Settings
from backend.services.literature.reporting import (
    PilotReportingService,
)


def parse_args() -> argparse.Namespace:
    settings = Settings()
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--workbook",
        type=Path,
        default=settings.review_path(settings.pilot_extraction_workbook_name),
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=settings.evaluation_path(settings.pilot_baseline_report_name),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=settings.evaluation_output_dir,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.workbook.exists():
        raise FileNotFoundError(args.workbook)
    settings = Settings().model_copy(
        update={"evaluation_output_dir": args.output_dir.resolve()}
    )
    PilotReportingService(settings).generate(
        baseline_path=args.baseline,
    )
    print(f"report_dir={args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
