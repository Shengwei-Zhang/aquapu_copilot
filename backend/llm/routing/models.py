"""Validated routing inputs, decisions, and execution metadata."""

from enum import StrEnum
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, Field

from backend.llm.routing.task_types import TaskType

T = TypeVar("T")


class TaskComplexity(StrEnum):
    DETERMINISTIC = "deterministic"
    SIMPLE = "simple"
    MODERATE = "moderate"
    COMPLEX = "complex"
    CRITICAL = "critical"


class RiskLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class ThinkingMode(StrEnum):
    DISABLED = "disabled"
    ENABLED = "enabled"


class ModelTier(StrEnum):
    NONE = "none"
    FLASH = "flash"
    PRO = "pro"


class RouteProfile(BaseModel):
    tier: ModelTier
    thinking: ThinkingMode
    reasoning_effort: str | None = None
    max_output_tokens: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(default=2, ge=0)
    max_concurrency: int = Field(default=1, ge=1)
    response_format: str | None = "json_object"
    cache_enabled: bool = True
    soft_input_target_tokens: int | None = Field(default=None, gt=0)


class RoutedModelConfig(BaseModel):
    alias: str
    context_window: int = Field(gt=0)


class RoutingPolicy(BaseModel):
    version: str
    flash_model: str
    pro_model: str
    models: dict[str, RoutedModelConfig]
    safety_margin_tokens: int = Field(ge=1024)
    safety_margin_fraction: float = Field(default=0.05, ge=0.05, lt=1)
    routes: dict[TaskType, RouteProfile]
    allow_model_fallback: bool = False

    def profile(self, task_type: TaskType) -> RouteProfile:
        return self.routes[task_type]

    def model_config_for(self, model_name: str) -> RoutedModelConfig:
        try:
            return self.models[model_name]
        except KeyError as exc:
            raise ValueError(f"Model {model_name!r} has no configured context window.") from exc


class TaskContext(BaseModel):
    task_type: TaskType
    complexity: TaskComplexity | None = None
    document_id: str | None = None
    document_type: str | None = None
    language: str | None = None
    input_token_estimate: int = Field(default=0, ge=0)
    page_count: int = Field(default=0, ge=0)
    table_count: int = Field(default=0, ge=0)
    figure_count: int = Field(default=0, ge=0)
    sample_count: int = Field(default=0, ge=0)
    has_cross_page_context: bool = False
    has_cross_table_context: bool = False
    has_multiple_candidate_links: bool = False
    has_ambiguous_fields: bool = False
    has_validation_failures: bool = False
    has_conflicting_values: bool = False
    requires_visual_input: bool = False
    risk_level: RiskLevel = RiskLevel.LOW
    human_review_required: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class RouteDecision(BaseModel):
    task_type: TaskType
    provider: str
    model_tier: ModelTier
    model_name: str | None
    thinking_mode: ThinkingMode
    reasoning_effort: str | None
    max_output_tokens: int = Field(ge=0)
    timeout_seconds: float = Field(gt=0)
    max_retries: int = Field(ge=0)
    max_concurrency: int = Field(ge=1)
    response_format: str | None
    allow_model_fallback: bool
    cache_enabled: bool
    routing_policy_version: str
    rationale_codes: list[str]
    route_reason_codes: list[str] = Field(default_factory=list)
    route_override: bool = False
    override_reason: str | None = None
    complexity_score: int | None = None
    escalated_from: str | None = None
    escalation_reason: str | None = None
    configured_model_alias: str | None = None
    model_context_window: int | None = Field(default=None, gt=0)
    safety_margin_tokens: int = Field(default=0, ge=0)
    effective_input_limit: int | None = Field(default=None, gt=0)
    soft_input_target_tokens: int | None = Field(default=None, gt=0)


class ProviderProvenance(BaseModel):
    provider: str
    route_scenario: str
    configured_model_alias: str
    resolved_model_name: str
    model_tier: ModelTier
    thinking_mode: ThinkingMode
    reasoning_effort: str | None = None
    prompt_version: str
    schema_version: str
    routing_policy_version: str
    request_hash: str
    response_hash: str
    cache_hit: bool = False
    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    billable: bool = True
    full_request_token_estimate: int = Field(ge=0)
    soft_input_target_tokens: int | None = Field(default=None, gt=0)
    effective_input_limit: int = Field(gt=0)
    soft_limit_exceeded: bool = False
    overrun_reason: str | None = None


class RoutedExecutionResult(BaseModel, Generic[T]):
    content: str | None = None
    parsed_result: T | None = None
    route_decision: RouteDecision
    model_name: str | None = None
    thinking_mode: ThinkingMode
    reasoning_effort: str | None = None
    latency_seconds: float = 0.0
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_hit: bool = False
    retry_count: int = 0
    validation_status: str
    error_type: str | None = None
    fallback_used: bool = False
    provider_request_id: str | None = None
    full_request_token_estimate: int = Field(default=0, ge=0)
    soft_limit_exceeded: bool = False
    overrun_reason: str | None = None
    provider_provenance: list[ProviderProvenance] = Field(default_factory=list)
