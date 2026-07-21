"""Re-evaluate v3 pilot packages against versioned gold assertions."""

import argparse
import csv
import json
from pathlib import Path

from backend.core.config import get_settings
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.services.literature.unified_preprocessing import PILOT_DOCUMENTS
from backend.services.literature.unified_validation_v3 import evaluate_gold


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workbook", type=Path, required=True)
    parser.add_argument("--gold-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.workbook.exists():
        raise SystemExit(f"Workbook not found: {args.workbook}")
    settings = get_settings()
    package_filename = (
        "final_package_v31.json" if "v3_1" in args.workbook.stem else "final_package_v3.json"
    )
    packages = [
        DocumentPackage.model_validate_json(
            (settings.unified_interim_dir / document_id / package_filename).read_text(
                encoding="utf-8"
            )
        )
        for document_id in PILOT_DOCUMENTS
    ]
    validations = evaluate_gold(packages, args.gold_dir)
    rows = [validation.model_dump(mode="json") for validation in validations]
    args.output.mkdir(parents=True, exist_ok=True)
    output_path = args.output / "gold_validation_report.csv"
    headers = list(rows[0]) if rows else []
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)
    passed = sum(validation.passed for validation in validations)
    summary = {
        "assertion_count": len(validations),
        "passed": passed,
        "failed": len(validations) - passed,
        "pass_rate": passed / len(validations) if validations else 0.0,
    }
    (args.output / "gold_validation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
