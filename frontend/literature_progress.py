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

PROVIDER_STAGE_NAMES = {"stage2", "stage3a", "stage3b", "stage4b_ai"}


def authoritative_source_jobs(inventory: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collapse historical same-source shadows into one visible job per source."""

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    passthrough: list[dict[str, Any]] = []
    for item in inventory:
        if not isinstance(item, dict):
            continue
        identity = (
            str(item.get("document_id") or ""),
            str(item.get("source_sha256") or ""),
        )
        if not all(identity):
            passthrough.append(item)
            continue
        groups.setdefault(identity, []).append(item)

    authoritative = []
    for matches in groups.values():
        live = [
            item for item in matches if str(item.get("status") or "") in {"running", "preflighting"}
        ]
        authoritative.append(max(live or matches, key=_authoritative_job_score))
    return sorted(
        [*authoritative, *passthrough],
        key=lambda item: (str(item.get("updated_at") or ""), str(item.get("job_id") or "")),
        reverse=True,
    )


def prefer_authoritative_source_job(
    selected: dict[str, Any],
    inventory: list[dict[str, Any]],
) -> dict[str, Any]:
    """Replace an empty queued/failed/paused shadow with its authoritative sibling.

    Older backends could briefly create duplicate records for a repeated upload.
    The UI must not keep polling the newer empty record when an immutable-source
    sibling already owns active work or a completed result.  This is intentionally
    a narrow compatibility rule: it changes only a queued or failed selection
    and only for an exact document/source identity match.
    """

    if str(selected.get("status") or "") not in {
        "queued",
        "failed",
        "paused_for_budget",
    }:
        return selected
    document_id = str(selected.get("document_id") or "")
    source_sha256 = str(selected.get("source_sha256") or "")
    if not document_id or not source_sha256:
        return selected
    matches = [
        item
        for item in inventory
        if isinstance(item, dict)
        and str(item.get("document_id") or "") == document_id
        and str(item.get("source_sha256") or "") == source_sha256
    ]
    if not matches:
        return selected
    live = [
        item for item in matches if str(item.get("status") or "") in {"running", "preflighting"}
    ]
    return max(live or matches, key=_authoritative_job_score)


def _authoritative_job_score(item: dict[str, Any]) -> tuple[float, int, int, int, str, str]:
    passed = {"completed", "passed", "passed_with_warnings", "reused_validated"}
    progress = 0.0
    for state in item.get("stage_states") or []:
        if not isinstance(state, dict):
            continue
        progress += (
            100.0
            if str(state.get("status") or "") in passed
            else float(state.get("progress_percent") or 0.0)
        )
    status = str(item.get("status") or "")
    completed_bonus = int(status in {"completed", "completed_with_issues"})
    usage = item.get("usage") or {}
    calls = int(usage.get("billable_calls") or 0)
    artifacts = len(item.get("artifacts") or {})
    return (
        progress,
        completed_bonus,
        calls,
        artifacts,
        str(item.get("updated_at") or ""),
        str(item.get("job_id") or ""),
    )


def literature_job_progress(job: dict[str, Any]) -> dict[str, Any]:
    """Build milestone progress strictly from the persisted job contract."""

    target = str(job.get("target_stage") or "")
    stages = STAGE_ORDER[: STAGE_ORDER.index(target) + 1] if target in STAGE_ORDER else STAGE_ORDER

    raw_states = {
        str(item.get("stage")): item
        for item in (job.get("stage_states") or [])
        if isinstance(item, dict) and item.get("stage")
    }
    rows: list[dict[str, Any]] = []
    completed = 0
    current_stage_fraction = 0.0
    current_stage: str | None = None
    failed_stage: str | None = None
    blocked_stage: str | None = None
    for stage in stages:
        state = raw_states.get(stage, {})
        stage_status = str(state.get("status") or "not_started")
        if stage_status in PASSED_STAGE_STATUSES:
            completed += 1
            stage_percent = 100.0
        elif stage_status == "running":
            current_stage = stage
            stage_percent = min(100.0, max(0.0, float(state.get("progress_percent") or 0.0)))
            current_stage_fraction = stage_percent / 100.0
        elif stage_status == "failed":
            failed_stage = stage
            stage_percent = min(100.0, max(0.0, float(state.get("progress_percent") or 0.0)))
        elif stage_status == "budget_blocked":
            blocked_stage = stage
            stage_percent = min(100.0, max(0.0, float(state.get("progress_percent") or 0.0)))
            current_stage_fraction = stage_percent / 100.0
        else:
            stage_percent = 0.0
        progress_completed = int(state.get("progress_completed") or 0)
        progress_total = int(state.get("progress_total") or 0)
        progress_unit = str(state.get("progress_unit") or "work units")
        phase = str(state.get("progress_phase") or "")
        work_detail = phase
        if progress_total:
            counter = f"{progress_completed}/{progress_total} {progress_unit}"
            work_detail = f"{phase} · {counter}" if phase else counter
        rows.append(
            {
                "stage": stage,
                "work": STAGE_LABELS[stage],
                "progress": round(stage_percent, 1),
                "current_work": work_detail,
                "status": stage_status,
                "validation": state.get("validation_status") or "—",
                "error": state.get("error") or "",
            }
        )

    persisted_status = str(job.get("status") or "unknown")
    total = len(stages)
    if current_stage:
        current_state = raw_states.get(current_stage, {})
        current_percent = float(current_state.get("progress_percent") or 0.0)
        current_phase = str(current_state.get("progress_phase") or STAGE_LABELS[current_stage])
        headline = f"Running {current_stage.upper()} · {current_phase} · {current_percent:.0f}%"
    elif blocked_stage:
        headline = f"Paused at {blocked_stage.upper()} · cumulative DeepSeek budget exhausted"
    elif failed_stage:
        headline = f"Failed at {failed_stage.upper()} · {STAGE_LABELS[failed_stage]}"
    elif persisted_status == "queued":
        headline = "Queued for DeepSeek processing"
    elif persisted_status == "completed_with_issues":
        headline = "Pipeline completed with review issues"
    elif persisted_status == "completed":
        headline = "Pipeline completed"
    elif persisted_status == "cancelled":
        headline = "Pipeline cancelled"
    else:
        headline = persisted_status.replace("_", " ").title()

    display_status = "paused_for_budget" if blocked_stage else persisted_status

    usage = job.get("usage") or {}
    billable_calls = int(usage.get("billable_calls") or 0)
    awaiting_first_usage = (
        persisted_status == "running"
        and current_stage in PROVIDER_STAGE_NAMES
        and billable_calls == 0
    )
    return {
        "status": display_status,
        "headline": headline,
        "completed_stages": completed,
        "total_stages": total,
        "fraction": (completed + current_stage_fraction) / total if total else 0.0,
        "overall_percent": (100.0 * (completed + current_stage_fraction) / total if total else 0.0),
        "current_stage": current_stage,
        "blocked_stage": blocked_stage,
        "terminal": persisted_status in TERMINAL_JOB_STATUSES and blocked_stage is None,
        "rows": rows,
        # DeepSeek reports exact token usage with the completed response.  Until
        # that response is raw-captured, displaying a numeric zero implies a
        # completed zero-token call and is therefore misleading.
        "awaiting_first_usage": awaiting_first_usage,
        "usage_updated_at": job.get("updated_at"),
        "usage": {
            "billable_calls": billable_calls,
            "input_tokens": int(usage.get("input_tokens") or 0),
            "output_tokens": int(usage.get("output_tokens") or 0),
            "semantic_calls": int(usage.get("semantic_calls") or 0),
            "transport_retry_attempts": int(usage.get("transport_retry_attempts") or 0),
        },
    }


def literature_job_display_errors(job: dict[str, Any]) -> list[str]:
    """Return actionable terminal errors without mislabelling a budget pause.

    The persisted job record remains ``failed`` for append-only lineage, but a
    ``budget_blocked`` stage is a resumable checkpoint rather than corrupt
    output.  Its provider-budget detail is already shown on the stage row and
    in the yellow resume guidance, so repeating the wrapper
    ``artifact validation failed`` as a red terminal error is misleading.
    """

    if any(
        str(state.get("status") or "") == "budget_blocked"
        for state in (job.get("stage_states") or [])
        if isinstance(state, dict)
    ):
        return []
    return [str(error) for error in (job.get("errors") or []) if str(error).strip()]
