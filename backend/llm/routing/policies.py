"""Load and validate the versioned DeepSeek routing policy."""

from pathlib import Path
from typing import Any

import yaml

from backend.core.config import Settings
from backend.llm.routing.models import (
    ModelTier,
    RoutedModelConfig,
    RouteProfile,
    RoutingPolicy,
    TaskComplexity,
)
from backend.llm.routing.task_types import TaskType

LEGACY_MODEL_NAMES = {"deepseek-chat", "deepseek-reasoner"}

DEFAULT_COMPLEXITIES: dict[TaskType, TaskComplexity] = {
    TaskType.DETERMINISTIC_VALIDATION: TaskComplexity.DETERMINISTIC,
    TaskType.METADATA_EXTRACTION: TaskComplexity.SIMPLE,
    TaskType.DOCUMENT_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.SECTION_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_DOCUMENT_PROFILE: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_SECTION_MAP: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_PU_SAMPLE_FORMULATION_EXTRACTION_COMPLEX: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_PU_PROCEDURE_EXTRACTION: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_PU_TEST_MEASUREMENT_EXTRACTION_COMPLEX: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_SAMPLE_RELATION_RESOLUTION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_CROSS_PACK_FACT_RESOLUTION: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_METHOD_MEASUREMENT_LINKAGE: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_RELATION_COMPLETENESS_AUDIT: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_UNIT_BASIS_NORMALIZATION: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_SLASH_EXPRESSION_CLASSIFICATION: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_CHEMISTRY_DERIVATION_AUDIT: TaskComplexity.COMPLEX,
    TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW: TaskComplexity.SIMPLE,
    TaskType.LITERATURE_EVIDENCE_BOUND_REVIEW_AMBIGUOUS: TaskComplexity.COMPLEX,
    TaskType.FIGURE_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.TABLE_SEMANTIC_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.SINGLE_TABLE_EXTRACTION: TaskComplexity.SIMPLE,
    TaskType.MATERIAL_ROLE_CLASSIFICATION: TaskComplexity.SIMPLE,
    TaskType.MATERIAL_NAME_NORMALIZATION: TaskComplexity.SIMPLE,
    TaskType.SAMPLE_DEFINITION: TaskComplexity.COMPLEX,
    TaskType.EXPERIMENT_SERIES_DEFINITION: TaskComplexity.COMPLEX,
    TaskType.PROCEDURE_EXTRACTION: TaskComplexity.COMPLEX,
    TaskType.PROCEDURE_BRANCH_RECONSTRUCTION: TaskComplexity.CRITICAL,
    TaskType.TEST_METHOD_EXTRACTION: TaskComplexity.COMPLEX,
    TaskType.MEASUREMENT_EXTRACTION: TaskComplexity.SIMPLE,
    TaskType.CROSS_TABLE_LINKING: TaskComplexity.COMPLEX,
    TaskType.CROSS_PAGE_LINKING: TaskComplexity.COMPLEX,
    TaskType.CONFLICT_RESOLUTION: TaskComplexity.COMPLEX,
    TaskType.EVIDENCE_AUDIT: TaskComplexity.COMPLEX,
    TaskType.FINAL_MACHINE_AUDIT: TaskComplexity.CRITICAL,
    TaskType.JSON_REPAIR: TaskComplexity.SIMPLE,
}


def load_routing_policy(settings: Settings) -> RoutingPolicy:
    path = settings.deepseek_routing_config
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("DeepSeek routing configuration must be a YAML object.")
    yaml_version = str(raw.get("version") or "")
    if yaml_version != settings.current_routing_policy_version:
        raise ValueError(
            "Routing YAML version does not match application settings: "
            f"{yaml_version!r} != "
            f"{settings.current_routing_policy_version!r}"
        )
    models = _mapping(raw.get("models"), "models")
    routes_raw = _mapping(raw.get("routes"), "routes")
    flash_model = settings.deepseek_flash_model or _model_default(models, "flash")
    pro_model = settings.deepseek_pro_model or _model_default(models, "pro")
    _validate_model_name(flash_model)
    _validate_model_name(pro_model)
    limits = _mapping(raw.get("limits"), "limits")
    safety_margin_tokens = int(limits.get("safety_margin_tokens") or 0)
    safety_margin_fraction = float(limits.get("safety_margin_fraction") or 0)
    configured_models = {
        flash_model: _model_config(models, "flash", flash_model),
        pro_model: _model_config(models, "pro", pro_model),
    }
    routes: dict[TaskType, RouteProfile] = {}
    for task_type in TaskType:
        route_data = _mapping(routes_raw.get(task_type.value), task_type.value)
        profile = RouteProfile.model_validate(route_data)
        updates: dict[str, Any] = {}
        configured = settings.model_fields_set
        if profile.tier == ModelTier.FLASH:
            if "deepseek_flash_read_timeout_seconds" in configured:
                updates["timeout_seconds"] = settings.deepseek_flash_read_timeout_seconds
            if "deepseek_flash_max_concurrency" in configured:
                updates["max_concurrency"] = settings.deepseek_flash_max_concurrency
        elif profile.tier == ModelTier.PRO:
            timeout_field = (
                "deepseek_pro_max_read_timeout_seconds"
                if profile.reasoning_effort == "max"
                else "deepseek_pro_read_timeout_seconds"
            )
            if timeout_field in configured:
                updates["timeout_seconds"] = getattr(settings, timeout_field)
            if "deepseek_pro_max_concurrency" in configured:
                updates["max_concurrency"] = settings.deepseek_pro_max_concurrency
        if "deepseek_max_retries" in configured:
            updates["max_retries"] = min(profile.max_retries, settings.deepseek_max_retries)
        routes[task_type] = profile.model_copy(update=updates)
    return RoutingPolicy(
        version=settings.current_routing_policy_version,
        flash_model=flash_model,
        pro_model=pro_model,
        models=configured_models,
        safety_margin_tokens=safety_margin_tokens,
        safety_margin_fraction=safety_margin_fraction,
        routes=routes,
        allow_model_fallback=settings.deepseek_allow_model_fallback,
    )


def _mapping(value: Any, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Routing policy field {name!r} must be an object.")
    return value


def _model_default(models: dict[str, Any], tier: str) -> str:
    value = _mapping(models.get(tier), tier).get("default")
    if not isinstance(value, str) or not value:
        raise ValueError(f"Routing policy model {tier!r} requires a default.")
    return value


def _model_config(
    models: dict[str, Any],
    tier: str,
    resolved_name: str,
) -> RoutedModelConfig:
    value = _mapping(models.get(tier), tier)
    context_window = value.get("context_window")
    if not isinstance(context_window, int) or context_window <= 0:
        raise ValueError(f"Routing policy model {tier!r} requires a positive context_window.")
    alias = str(value.get("alias") or tier)
    return RoutedModelConfig(
        alias=alias,
        context_window=context_window,
    )


def _validate_model_name(value: str) -> None:
    if value in LEGACY_MODEL_NAMES:
        raise ValueError(f"Legacy DeepSeek model name is prohibited: {value}")
