"""Execute the frozen Wave 3 Stage 3A extraction request set."""

from __future__ import annotations

import argparse
import json

from backend.services.literature import (
    production_batch1_wave2_stage3a_extraction_r1 as implementation,
)
from backend.services.literature.production_batch1_wave3_stage2_execution_r1 import (
    DOCUMENT_ID,
)

VERSION = "production-batch1-wave3-stage3a-extraction-r1"
PLAN_VERSION = "production-batch1-wave3-stage3a-plan-r1"
BASELINE = {
    "billable_calls": 397,
    "input_tokens": 3_689_529,
    "output_tokens": 775_823,
}
INCREMENTAL_CAP = {
    "billable_calls": 49,
    "input_tokens": 569_357,
    "output_tokens": 294_000,
}
CUMULATIVE_CAP = {
    "billable_calls": 446,
    "input_tokens": 4_258_886,
    "output_tokens": 1_069_823,
}
APPROVED = {
    "input_snapshot": "8edd0e632851498413c972b43f938aecb1b772648d7156472ecf95be6163c7b7",
    "execution_plan": "8eec44c87d172277233c32451620ef65d33edc95a5bd6fff5a312c99f66eff13",
    "request_set": "29a950ee13a2d77ea7478231d88def18d98972e1852111b99a75fc98c9297774",
    "budget": "4eadcab6ce0f3d7518dfc4a0a251c842df65639ffa1bd7adb03fd31514043996",
    "stability": "db3f941a4da0dd7eb43d6c0fbfdbf150a62f222c7a9f6633c4d50bc6e033a6a0",
}


def _configure() -> None:
    implementation.__dict__.update(
        {
            "VERSION": VERSION,
            "PLAN_VERSION": PLAN_VERSION,
            "DOCUMENTS": (DOCUMENT_ID,),
            "BASELINE": BASELINE,
            "INCREMENTAL_CAP": INCREMENTAL_CAP,
            "CUMULATIVE_CAP": CUMULATIVE_CAP,
            "DOC_ATTEMPT_CAP": {DOCUMENT_ID: 49},
            "DOC_REPAIR_CAP": {DOCUMENT_ID: 6},
            "APPROVED": APPROVED,
            "FORMAL_CALLS": 39,
            "STRUCTURED_REPAIR_RESERVE": 6,
            "TRANSPORT_RETRY_RESERVE": 4,
            "MAXIMUM_ATTEMPTS": 49,
        }
    )


def run(*, resume_only: bool = False) -> dict[str, object]:
    _configure()
    return implementation.run(resume_only=resume_only)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
