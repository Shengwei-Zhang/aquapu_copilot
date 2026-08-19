"""Regression coverage for Literature Extraction start controls."""

from frontend.literature_controls import (
    literature_default_execution_mode,
    literature_default_target_stage,
    literature_start_blockers,
    literature_target_stage_options,
)


def test_mock_local_defaults_to_supported_stage4a_target() -> None:
    options = literature_target_stage_options("mock-local")

    assert options[-1] == "stage4a"
    assert "stage4b_ai" not in options
    assert literature_start_blockers(
        mode="mock-local",
        target_stage=options[-1],
        generation_ready=False,
        real_api_enabled=False,
        confirm_real_api=False,
        confirm_ai_final_review=False,
    ) == []


def test_deepseek_ai_final_target_requires_both_confirmations() -> None:
    assert literature_target_stage_options("deepseek")[-1] == "stage4b_ai"
    assert literature_start_blockers(
        mode="deepseek",
        target_stage="stage4b_ai",
        generation_ready=True,
        real_api_enabled=True,
        confirm_real_api=False,
        confirm_ai_final_review=False,
    ) == [
        "Confirm the billed DeepSeek run.",
        "Confirm delegation of the final evidence-bound AI review.",
    ]


def test_deepseek_start_reports_missing_deployment_capabilities() -> None:
    assert literature_start_blockers(
        mode="deepseek",
        target_stage="stage4a",
        generation_ready=False,
        real_api_enabled=False,
        confirm_real_api=True,
        confirm_ai_final_review=False,
    ) == [
        "Configure the DeepSeek API key and model IDs on the backend.",
        "Set AQUAPU_ALLOW_REAL_API=true in the backend deployment.",
    ]


def test_configured_real_provider_is_the_default_full_pipeline() -> None:
    assert (
        literature_default_execution_mode(
            generation_ready=True,
            real_api_enabled=True,
        )
        == "deepseek"
    )
    assert literature_default_target_stage("deepseek") == "stage4b_ai"


def test_unconfigured_provider_falls_back_to_local_validation() -> None:
    assert (
        literature_default_execution_mode(
            generation_ready=True,
            real_api_enabled=False,
        )
        == "mock-local"
    )
    assert literature_default_target_stage("mock-local") == "stage4a"
