"""Prepare and validate artifact-tool Stage 4A workbook for Wave 3."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.services.literature import (
    production_batch1_wave2_stage4a_r1 as implementation,
)
from backend.services.literature.stage4a_deterministic import _apply_ooxml_compatibility

implementation.VERSION = "production-batch1-wave3-stage4a-review-r1"
implementation.STAGE3B_REVISION = "production-batch1-wave3-stage3b-deterministic-r1"
implementation.STAGE3C_REVISION = "production-batch1-wave3-stage3c-deterministic-r1"
implementation.LEDGER = {
    "billable_calls": 437,
    "input_tokens": 4_089_215,
    "output_tokens": 838_198,
}
implementation.DOCUMENTS = ("LIT-75B95F7E59B0",)  # type: ignore[attr-defined,assignment]


def _compatibility(workbook_path: Path) -> None:
    """Apply minimal OOXML metadata without an alternate workbook authoring library."""
    _apply_ooxml_compatibility(workbook_path)


implementation._ensure_excel_compatibility = _compatibility


def prepare() -> dict[str, object]:
    return implementation.prepare()


def finalize(*, resume_only: bool = False) -> dict[str, object]:
    return implementation.finalize(resume_only=resume_only)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    result = prepare() if args.prepare else finalize(resume_only=args.resume_only)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
