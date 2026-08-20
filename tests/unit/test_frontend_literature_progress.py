"""Regression coverage for truthful literature job progress."""

from frontend.literature_progress import literature_job_progress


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
