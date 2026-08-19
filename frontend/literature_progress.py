"""Deterministic presentation model for literature-pipeline progress."""

from typing import Any

STAGE_ORDER = ("stage2", "stage3a", "stage3b", "stage3c", "stage4a", "stage4b_ai")

STAGE_LABELS = {
    "stage2": "Document structure and context",
    "stage3a": "Structured candidate extraction",
    "stage3b": "Entity relationships and linkage",
    "stage3c": "Deterministic normalization",
    "stage4a": "Review workbook export",
    "stage4b_ai": "Evidence-bound AI final review",
}

TERMINAL_JOB_STATUSES = {
    "completed",
    "completed_with_issues",
    "failed",
    "cancelled",
}

PASSED_STAGE_STATUSES = {
    "completed",
    "passed",
    "passed_with_warnings",
    "reused_validated",
}


def literature_job_progress(job: dict[str, Any]) -> dict[str, Any]:
    """Build milestone progress strictly from the persisted job contract."""

    target = str(job.get("target_stage") or "")
    stages = (
        STAGE_ORDER[: STAGE_ORDER.index(target) + 1]
        if target in STAGE_ORDER
        else STAGE_ORDER
    )

    raw_states = {
        str(item.get("stage")): item
        for item in (job.get("stage_states") or [])
        if isinstance(item, dict) and item.get("stage")
    }
    rows: list[dict[str, Any]] = []
    completed = 0
    current_stage: str | None = None
    failed_stage: str | None = None
    for stage in stages:
        state = raw_states.get(stage, {})
        stage_status = str(state.get("status") or "not_started")
        if stage_status in PASSED_STAGE_STATUSES:
            completed += 1
        elif stage_status == "running":
            current_stage = stage
        elif stage_status == "failed":
            failed_stage = stage
        rows.append(
            {
                "stage": stage,
                "work": STAGE_LABELS[stage],
                "status": stage_status,
                "validation": state.get("validation_status") or "—",
                "error": state.get("error") or "",
            }
        )

    status = str(job.get("status") or "unknown")
    total = len(stages)
    if current_stage:
        headline = f"Running {current_stage.upper()} · {STAGE_LABELS[current_stage]}"
    elif failed_stage:
        headline = f"Failed at {failed_stage.upper()} · {STAGE_LABELS[failed_stage]}"
    elif status == "queued":
        headline = "Queued for DeepSeek processing"
    elif status == "completed_with_issues":
        headline = "Pipeline completed with review issues"
    elif status == "completed":
        headline = "Pipeline completed"
    elif status == "cancelled":
        headline = "Pipeline cancelled"
    else:
        headline = status.replace("_", " ").title()

    usage = job.get("usage") or {}
    return {
        "status": status,
        "headline": headline,
        "completed_stages": completed,
        "total_stages": total,
        "fraction": completed / total if total else 0.0,
        "current_stage": current_stage,
        "terminal": status in TERMINAL_JOB_STATUSES,
        "rows": rows,
        "usage": {
            "billable_calls": int(usage.get("billable_calls") or 0),
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
        },
    }
