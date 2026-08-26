"""Regression coverage for truthful literature job progress."""

import pytest

from frontend.literature_progress import (
    authoritative_source_jobs,
    literature_job_display_errors,
    literature_job_progress,
    prefer_authoritative_source_job,
)


def test_queued_shadow_is_replaced_by_running_job_for_same_source() -> None:
    queued = {
        "job_id": "JOB-QUEUED",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "queued",
        "updated_at": "2026-08-21T02:10:00Z",
    }
    running = {
        "job_id": "JOB-RUNNING",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "running",
        "updated_at": "2026-08-21T02:09:00Z",
    }

    assert prefer_authoritative_source_job(queued, [queued, running]) == running


def test_queued_job_is_unchanged_without_exact_running_source_match() -> None:
    queued = {
        "job_id": "JOB-QUEUED",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "queued",
    }
    different_source = {
        "job_id": "JOB-RUNNING",
        "document_id": "LIT-SAME",
        "source_sha256": "b" * 64,
        "status": "running",
    }

    assert prefer_authoritative_source_job(queued, [different_source]) is queued


def test_nonqueued_selection_is_never_replaced() -> None:
    completed = {
        "job_id": "JOB-COMPLETED",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "completed",
    }
    running = {**completed, "job_id": "JOB-RUNNING", "status": "running"}

    assert prefer_authoritative_source_job(completed, [running]) is completed


def test_completed_result_is_preferred_over_empty_queued_shadow() -> None:
    queued = {
        "job_id": "JOB-QUEUED",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "queued",
    }
    completed = {
        "job_id": "JOB-COMPLETED",
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "completed",
    }

    assert prefer_authoritative_source_job(queued, [queued, completed]) == completed


def test_progressed_failed_job_is_preferred_over_newer_empty_failed_shadow() -> None:
    source = {
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "failed",
        "artifacts": {"stage2": "/stage2"},
    }
    progressed = {
        **source,
        "job_id": "JOB-PROGRESSED",
        "updated_at": "2026-08-21T02:00:00Z",
        "usage": {"billable_calls": 48},
        "stage_states": [
            {"stage": "stage2", "status": "completed", "progress_percent": 100},
            {"stage": "stage3a", "status": "failed", "progress_percent": 61},
        ],
    }
    shadow = {
        **source,
        "job_id": "JOB-SHADOW",
        "updated_at": "2026-08-21T03:00:00Z",
        "usage": {},
        "stage_states": [
            {"stage": "stage2", "status": "completed", "progress_percent": 100},
            {"stage": "stage3a", "status": "failed", "progress_percent": 0},
        ],
    }

    assert prefer_authoritative_source_job(shadow, [shadow, progressed]) == progressed


def test_job_inventory_hides_same_source_shadow_from_primary_listing() -> None:
    common = {
        "document_id": "LIT-SAME",
        "source_sha256": "a" * 64,
        "status": "failed",
    }
    checkpoint_owner = {
        **common,
        "job_id": "JOB-CHECKPOINT",
        "updated_at": "2026-08-21T02:00:00Z",
        "usage": {"billable_calls": 48},
        "stage_states": [
            {"stage": "stage2", "status": "completed", "progress_percent": 100},
            {"stage": "stage3a", "status": "failed", "progress_percent": 61},
        ],
    }
    shadow = {
        **common,
        "job_id": "JOB-SHADOW",
        "updated_at": "2026-08-21T03:00:00Z",
        "usage": {},
        "stage_states": [
            {"stage": "stage2", "status": "completed", "progress_percent": 100},
            {"stage": "stage3a", "status": "failed", "progress_percent": 0},
        ],
    }

    assert authoritative_source_jobs([shadow, checkpoint_owner]) == [checkpoint_owner]


def test_progress_uses_only_completed_stage_milestones() -> None:
    progress = literature_job_progress(
        {
            "status": "running",
            "target_stage": "stage4a",
            "usage": {
                "billable_calls": 7,
                "input_tokens": 1234,
                "output_tokens": 321,
            },
            "stage_states": [
                {"stage": "stage2", "status": "completed", "validation_status": "valid"},
                {"stage": "stage3a", "status": "running"},
                {"stage": "stage3b", "status": "not_started"},
                {"stage": "stage3c", "status": "not_started"},
                {"stage": "stage4a", "status": "not_started"},
            ],
        }
    )

    assert progress["fraction"] == 0.2
    assert progress["completed_stages"] == 1
    assert progress["current_stage"] == "stage3a"
    assert progress["headline"].startswith("Running STAGE3A")
    assert progress["usage"]["billable_calls"] == 7
    assert progress["terminal"] is False
    assert progress["awaiting_first_usage"] is False


def test_running_stage_percentage_contributes_to_overall_progress() -> None:
    progress = literature_job_progress(
        {
            "status": "running",
            "target_stage": "stage4a",
            "usage": {"billable_calls": 3},
            "stage_states": [
                {"stage": "stage2", "status": "completed"},
                {
                    "stage": "stage3a",
                    "status": "running",
                    "progress_percent": 50,
                    "progress_phase": "Candidate extraction",
                    "progress_completed": 4,
                    "progress_total": 8,
                    "progress_unit": "batches",
                },
            ],
        }
    )

    assert progress["fraction"] == 0.3
    assert progress["overall_percent"] == 30.0
    assert progress["headline"] == "Running STAGE3A · Candidate extraction · 50%"
    assert progress["rows"][1]["progress"] == 50.0
    assert progress["rows"][1]["current_work"] == ("Candidate extraction · 4/8 batches")


def test_running_provider_stage_marks_first_usage_as_pending() -> None:
    progress = literature_job_progress(
        {
            "status": "running",
            "target_stage": "stage4b_ai",
            "updated_at": "2026-08-20T16:19:22Z",
            "usage": {},
            "stage_states": [
                {"stage": "stage2", "status": "running"},
                {"stage": "stage3a", "status": "not_started"},
            ],
        }
    )

    assert progress["awaiting_first_usage"] is True
    assert progress["usage"]["billable_calls"] == 0
    assert progress["usage_updated_at"] == "2026-08-20T16:19:22Z"


def test_deterministic_stage_zero_usage_is_not_marked_pending() -> None:
    progress = literature_job_progress(
        {
            "status": "running",
            "target_stage": "stage3c",
            "usage": {},
            "stage_states": [
                {"stage": "stage2", "status": "completed"},
                {"stage": "stage3a", "status": "completed"},
                {"stage": "stage3b", "status": "completed"},
                {"stage": "stage3c", "status": "running"},
            ],
        }
    )

    assert progress["awaiting_first_usage"] is False


def test_progress_stops_at_the_frozen_target_stage() -> None:
    progress = literature_job_progress(
        {
            "status": "completed",
            "target_stage": "stage3b",
            "stage_states": [
                {"stage": "stage2", "status": "completed"},
                {"stage": "stage3a", "status": "completed"},
                {"stage": "stage3b", "status": "completed"},
                {"stage": "stage3c", "status": "not_started"},
            ],
        }
    )

    assert progress["fraction"] == 1.0
    assert progress["total_stages"] == 3
    assert [row["stage"] for row in progress["rows"]] == [
        "stage2",
        "stage3a",
        "stage3b",
    ]
    assert progress["terminal"] is True


def test_failed_stage_is_explicit_without_inflating_progress() -> None:
    progress = literature_job_progress(
        {
            "status": "failed",
            "target_stage": "stage3a",
            "stage_states": [
                {"stage": "stage2", "status": "completed"},
                {"stage": "stage3a", "status": "failed", "error": "schema failure"},
            ],
        }
    )

    assert progress["fraction"] == 0.5
    assert progress["headline"].startswith("Failed at STAGE3A")
    assert progress["rows"][1]["error"] == "schema failure"


def test_budget_blocked_stage_preserves_checkpoint_progress() -> None:
    progress = literature_job_progress(
        {
            "status": "failed",
            "target_stage": "stage4b_ai",
            "stage_states": [
                {"stage": "stage2", "status": "completed"},
                {
                    "stage": "stage3a",
                    "status": "budget_blocked",
                    "validation_status": "budget_blocked",
                    "progress_percent": 61.0,
                    "progress_completed": 19,
                    "progress_total": 22,
                    "progress_unit": "batches",
                },
            ],
        }
    )

    assert progress["blocked_stage"] == "stage3a"
    assert progress["status"] == "paused_for_budget"
    assert progress["terminal"] is False
    assert progress["headline"].startswith("Paused at STAGE3A")
    assert progress["rows"][1]["progress"] == 61.0
    assert progress["overall_percent"] == pytest.approx(26.8333333333)


def test_budget_pause_hides_only_misleading_terminal_wrapper_error() -> None:
    job = {
        "status": "failed",
        "errors": ["LiteratureJobError: stage2 artifact validation failed"],
        "stage_states": [
            {
                "stage": "stage2",
                "status": "budget_blocked",
                "error": (
                    "ProviderBudgetExceeded: remaining output budget cannot preserve "
                    "frozen max_tokens"
                ),
            }
        ],
    }

    assert literature_job_display_errors(job) == []


def test_real_validation_failure_remains_visible() -> None:
    job = {
        "status": "failed",
        "errors": ["LiteratureJobError: stage2 artifact validation failed"],
        "stage_states": [{"stage": "stage2", "status": "failed"}],
    }

    assert literature_job_display_errors(job) == job["errors"]
