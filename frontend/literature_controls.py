"""Pure UI contract helpers for Literature Extraction execution controls."""

BASE_TARGET_STAGES = ("stage2", "stage3a", "stage3b", "stage3c", "stage4a")
AI_FINAL_TARGET_STAGE = "stage4b_ai"


def literature_default_execution_mode(
    *,
    generation_ready: bool,
    real_api_enabled: bool,
) -> str:
    """Prefer the configured real provider and fail visibly back to local validation."""

    return "deepseek" if generation_ready and real_api_enabled else "mock-local"


def literature_default_target_stage(mode: str) -> str:
    """Use the complete evidence-review pipeline for real provider runs."""

    return AI_FINAL_TARGET_STAGE if mode == "deepseek" else "stage4a"


def literature_target_stage_options(mode: str) -> list[str]:
    """Return only target stages supported by the selected execution mode."""

    options = list(BASE_TARGET_STAGES)
    if mode == "deepseek":
        options.append(AI_FINAL_TARGET_STAGE)
    return options


def literature_start_blockers(
    *,
    mode: str,
    target_stage: str,
    generation_ready: bool,
    real_api_enabled: bool,
    confirm_real_api: bool,
    confirm_ai_final_review: bool,
) -> list[str]:
    """Explain unmet confirmations that must disable the pipeline start button."""

    blockers: list[str] = []
    if mode == "deepseek":
        if not generation_ready:
            blockers.append("Configure the DeepSeek API key and model IDs on the backend.")
        if not real_api_enabled:
            blockers.append("Set AQUAPU_ALLOW_REAL_API=true in the backend deployment.")
        if not confirm_real_api:
            blockers.append("Confirm the billed DeepSeek run.")
    if target_stage == AI_FINAL_TARGET_STAGE and not confirm_ai_final_review:
        blockers.append("Confirm delegation of the final evidence-bound AI review.")
    return blockers
