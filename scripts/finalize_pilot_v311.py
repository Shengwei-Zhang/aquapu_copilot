"""Apply v3.1.1 corrections and generate its review/report artifacts."""

from pathlib import Path

from backend.core.config import Settings
from backend.services.literature.audit_v311 import (
    append_usage,
    migrate_v31_real_usage,
    read_usage,
)
from backend.services.literature.unified_export_v311 import export_v311
from backend.services.literature.unified_pipeline_v311 import (
    run_pilot_finalization_v311,
)


def main() -> int:
    settings = Settings()
    packages = run_pilot_finalization_v311(settings)
    append_usage(migrate_v31_real_usage())
    usage = read_usage()
    for record in usage:
        if record.api_status.value == "success" and record.billable_api_call:
            record.http_status = 200
    append_usage(usage)
    export_v311(
        packages,
        workbook_path=Path(
            "data/review/unified_extraction_review_v3_1_1.xlsx"
        ),
        evaluation_dir=Path("data/evaluation"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
