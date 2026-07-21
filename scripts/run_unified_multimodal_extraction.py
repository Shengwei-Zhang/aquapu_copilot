"""Run unified multimodal v1 for the two hard-allowlisted pilot PDFs."""

import argparse
from pathlib import Path

from backend.core.config import get_settings
from backend.services.literature.unified_export import export_unified_review
from backend.services.literature.unified_pipeline import run_unified_pipeline
from backend.services.literature.unified_preprocessing import PILOT_DOCUMENTS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--document-id",
        action="append",
        choices=sorted(PILOT_DOCUMENTS),
        help="May be repeated. Defaults to both v1 pilot documents.",
    )
    parser.add_argument(
        "--literature-dir",
        type=Path,
        default=Path("data/real_data/literature"),
    )
    parser.add_argument(
        "--skip-deepseek",
        action="store_true",
        help="Deterministic preprocessing only; intended for tests and diagnostics.",
    )
    parser.add_argument(
        "--force-output",
        action="store_true",
        help="Explicitly replace the unified workbook. Never use for reviewed data.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = get_settings()
    document_ids = args.document_id or list(PILOT_DOCUMENTS)
    packages = run_unified_pipeline(
        document_ids=document_ids,
        literature_dir=args.literature_dir,
        settings=settings,
        run_deepseek=not args.skip_deepseek,
    )
    report = export_unified_review(
        packages,
        workbook_path=Path("data/review/unified_extraction_review.xlsx"),
        report_json_path=Path("data/evaluation/unified_extraction_report.json"),
        report_markdown_path=Path("data/evaluation/unified_extraction_report.md"),
        force=args.force_output,
    )
    for document_id, item in report["documents"].items():
        print(document_id, item["counts"], item["acceptance"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
