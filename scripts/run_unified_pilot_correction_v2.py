"""Generate corrected v2 review artifacts for exactly two pilot documents."""

import argparse
import json
from pathlib import Path
from typing import Any

from backend.core.config import get_settings
from backend.services.literature.unified_export_v2 import export_v2
from backend.services.literature.unified_pipeline_v2 import run_pilot_correction_v2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--literature-dir",
        type=Path,
        default=Path("data/real_data/literature"),
    )
    parser.add_argument(
        "--force-output",
        action="store_true",
        help="Explicitly replace unreviewed v2 output.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    packages = run_pilot_correction_v2(
        literature_dir=args.literature_dir,
        settings=get_settings(),
    )
    baseline = _read_json(Path("data/evaluation/unified_extraction_report.json"))
    report = export_v2(
        packages,
        workbook_path=Path("data/review/unified_extraction_review_v2.xlsx"),
        report_json_path=Path(
            "data/evaluation/unified_extraction_v2_report.json"
        ),
        report_markdown_path=Path(
            "data/evaluation/unified_extraction_v2_report.md"
        ),
        diff_path=Path("data/evaluation/unified_extraction_v2_diff.csv"),
        baseline_report=baseline,
        force=args.force_output,
    )
    print(json.dumps(report, ensure_ascii=False))
    return 0


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = json.loads(path.read_text(encoding="utf-8"))
    return value if isinstance(value, dict) else {}


if __name__ == "__main__":
    raise SystemExit(main())
