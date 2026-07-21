"""Generate v3 review artifacts for the fixed pilot allow-list."""

import argparse
import json
from pathlib import Path

from backend.core.config import get_settings
from backend.services.literature.unified_export_v3 import export_v3
from backend.services.literature.unified_export_v31 import export_v31
from backend.services.literature.unified_pipeline_v3 import run_pilot_semantic_v3
from backend.services.literature.unified_pipeline_v31 import run_pilot_hardening_v31

PILOT_IDS = ("LIT-BF8CB545F1A3", "LIT-BCAE462C8926")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scope", choices=("pilot",), default="pilot")
    parser.add_argument(
        "--documents",
        default=",".join(PILOT_IDS),
        help="Must be the exact two-document pilot allow-list.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/review/unified_extraction_review_v3.xlsx"),
    )
    parser.add_argument(
        "--literature-dir",
        type=Path,
        default=Path("data/real_data/literature"),
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force-output", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requested = tuple(value.strip() for value in args.documents.split(","))
    if set(requested) != set(PILOT_IDS) or len(requested) != len(PILOT_IDS):
        raise SystemExit("v3 only permits LIT-BF8CB545F1A3 and LIT-BCAE462C8926")
    settings = get_settings()
    is_v31 = "v3_1" in args.output.stem
    if is_v31:
        packages, validations = run_pilot_hardening_v31(
            literature_dir=args.literature_dir,
            settings=settings,
        )
    else:
        packages, cells, completeness = run_pilot_semantic_v3(
            literature_dir=args.literature_dir,
            settings=settings,
        )
    baseline_path = Path(
        "data/evaluation/unified_extraction_v3_report.json"
        if is_v31
        else "data/evaluation/unified_extraction_v2_report.json"
    )
    baseline = (
        json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {}
    )
    if is_v31:
        report = export_v31(
            packages,
            workbook_path=args.output,
            evaluation_dir=Path("data/evaluation"),
            validations=validations,
            baseline_report=baseline,
            force=args.force_output or args.resume,
        )
    else:
        report = export_v3(
            packages,
            workbook_path=args.output,
            evaluation_dir=Path("data/evaluation"),
            cell_validation=cells,
            completeness=completeness,
            baseline_report=baseline,
            force=args.force_output or args.resume,
        )
    print(json.dumps(report["acceptance"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
