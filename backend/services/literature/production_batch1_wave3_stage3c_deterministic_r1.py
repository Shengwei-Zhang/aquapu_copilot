"""Zero-provider deterministic Stage 3C closure for Production Batch 1 Wave 3."""

from __future__ import annotations

import argparse
import json

from backend.services.literature import (
    production_batch1_wave2_stage3c_deterministic_r1 as implementation,
)

implementation.VERSION = "production-batch1-wave3-stage3c-deterministic-r1"
implementation.STAGE3B_REVISION = "production-batch1-wave3-stage3b-deterministic-r1"
implementation.LEDGER = {
    "billable_calls": 437,
    "input_tokens": 4_089_215,
    "output_tokens": 838_198,
}
implementation.DOCUMENTS = ("LIT-75B95F7E59B0",)  # type: ignore[attr-defined,assignment]


def run(*, resume_only: bool = False) -> dict[str, object]:
    """Run the immutable Wave 3 Stage 3C closure or verify its resume."""
    return implementation.run(resume_only=resume_only)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
