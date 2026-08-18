"""Zero-provider completeness and formal Stage 3A closure for Wave 3."""

from __future__ import annotations

import argparse
import json

from backend.services.literature import (
    production_batch1_wave2_stage3a_closure_r2 as implementation,
)

implementation.VERSION = "production-batch1-wave3-stage3a-deterministic-completeness-r2"
implementation.EXTRACTION_VERSION = "production-batch1-wave3-stage3a-extraction-r1"
implementation.EXTRACTION_REPORT_SHA256 = (
    "0aa961275434f4e0ecdf819c3ab19fdb71f445fa8e5e6dfb436a1bb28e55c369"
)
implementation.SNAPSHOT_MANIFEST_SHA256 = (
    "c71fa6ecb54f38aa29c8f08aeb03b313f7b81fe69bee248887643d7294cc0279"
)
implementation.LEDGER = {
    "billable_calls": 437,
    "input_tokens": 4_089_215,
    "output_tokens": 838_198,
}
implementation.DOCUMENTS = ("LIT-75B95F7E59B0",)  # type: ignore[attr-defined,assignment]


def run(*, resume_only: bool = False) -> dict[str, object]:
    """Run the immutable Wave 3 closure or verify its zero-call resume."""
    return implementation.run(resume_only=resume_only)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
