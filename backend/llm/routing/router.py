"""Risk- and complexity-based DeepSeek route resolution."""

import math

from backend.llm.routing.models import (
    ModelTier,
    RiskLevel,
    RouteDecision,
    RouteProfile,
    RoutingPolicy,
    TaskComplexity,
    TaskContext,
    ThinkingMode,
)
from backend.llm.routing.policies import DEFAULT_COMPLEXITIES
from backend.llm.routing.task_types import TaskType


class DeepSeekRouter:
    """The single policy-backed routing entry used by production and validation."""

    def __init__(self, policy: RoutingPolicy) -> None:
        self.policy = policy

    def route(self, context: TaskContext) -> RouteDecision:
        return resolve_route(context, self.policy)


def resolve_route(context: TaskContext, policy: RoutingPolicy) -> RouteDecision:
    """Resolve one route using the documented fail-closed precedence."""

    if context.requires_visual_input:
        return _no_model(
            context,
            policy,
            provider="vision_preprocessing_required",
            rationale="visual_preprocessing_required",
        )
    complexity = context.complexity or DEFAULT_COMPLEXITIES[context.task_type]
    if complexity == TaskComplexity.DETERMINISTIC or context.metadata.get(
        "deterministic_match_available"
    ):
        return _no_model(
            context,
            policy,
            provider="deterministic",
            rationale="deterministic_task",
        )
    if (
        context.task_type == TaskType.PROCEDURE_BRANCH_RECONSTRUCTION
        and context.metadata.get("controlled_route_override") == "pro_high"
    ):
        decision = _decision(
            context,
            policy,
            _procedure_pro_high_profile(policy.profile(context.task_type)),
            ["controlled_ab_test_override"],
        ).model_copy(
            update={
                "route_override": True,
                "override_reason": "controlled_procedure_branch_ab_test",
            }
        )
    elif context.task_type == TaskType.PROCEDURE_BRANCH_RECONSTRUCTION:
        score, reasons = procedure_branch_complexity_score(context)
        escalation_reasons = _procedure_escalation_reasons(context, score)
        if escalation_reasons:
            decision = _decision(
                context,
                policy,
                _pro_max_profile(),
                [*reasons, *escalation_reasons],
            ).model_copy(
                update={
                    "complexity_score": score,
                    "escalated_from": "pro/high",
                    "escalation_reason": ",".join(escalation_reasons),
                }
            )
        else:
            decision = _decision(
                context,
                policy,
                _procedure_pro_high_profile(policy.profile(context.task_type)),
                reasons or ["procedure_branch_default_pro_high"],
            ).model_copy(update={"complexity_score": score})
    elif context.task_type == TaskType.LITERATURE_PU_EXTRACTION_COMPLETENESS_AUDIT:
        audit_class = str(context.metadata.get("audit_route_class") or "complex")
        base = policy.profile(context.task_type)
        if audit_class == "clear":
            decision = _decision(
                context,
                policy,
                _flash_simple_profile(base),
                ["completeness_clear_single_pack"],
            )
        elif audit_class == "cross_pack":
            decision = _decision(
                context,
                policy,
                _pro_medium_profile(base),
                ["completeness_cross_pack_or_multi_header"],
            )
        else:
            decision = _decision(
                context,
                policy,
                _completeness_pro_high_profile(base),
                ["completeness_explicit_complex_relation"],
            )
    elif context.risk_level == RiskLevel.CRITICAL or complexity == TaskComplexity.CRITICAL:
        decision = _decision(
            context,
            policy,
            _pro_max_profile(),
            ["critical_evidence_audit"],
        )
    elif (
        context.has_cross_page_context
        and context.has_cross_table_context
        and context.has_conflicting_values
    ):
        decision = _decision(
            context,
            policy,
            _pro_max_profile(),
            ["cross_page_reasoning", "cross_table_reasoning", "ambiguous_relationship"],
        )
    elif context.task_type == TaskType.FINAL_MACHINE_AUDIT:
        decision = _decision(
            context,
            policy,
            _pro_max_profile(),
            ["critical_evidence_audit"],
        )
    elif (
        context.task_type == TaskType.FIGURE_CLASSIFICATION
        and not context.has_cross_page_context
        and not context.has_cross_table_context
        and not context.has_conflicting_values
        and context.risk_level != RiskLevel.HIGH
    ):
        decision = _decision(
            context,
            policy,
            _flash_simple_profile(policy.profile(context.task_type)),
            ["bounded_ambiguous_figure_caption"],
        )
    elif _requires_pro_high(context):
        decision = _decision(
            context,
            policy,
            _pro_high_profile(policy.profile(context.task_type)),
            _pro_rationales(context),
        )
    elif complexity == TaskComplexity.MODERATE:
        decision = _decision(
            context,
            policy,
            _flash_thinking_profile(),
            ["ambiguous_relationship"],
        )
    elif complexity == TaskComplexity.SIMPLE:
        profile = policy.profile(context.task_type)
        if profile.tier != ModelTier.FLASH:
            profile = _flash_simple_profile(profile)
        decision = _decision(
            context,
            policy,
            profile,
            ["simple_structured_extraction"],
        )
    else:
        decision = _decision(
            context,
            policy,
            _pro_high_profile(policy.profile(context.task_type)),
            ["ambiguous_relationship"],
        )
    return _apply_recovery_overrides(decision, context, policy)


def _apply_recovery_overrides(
    decision: RouteDecision,
    context: TaskContext,
    policy: RoutingPolicy,
) -> RouteDecision:
    """Bounded recovery may raise output reserve or lower thinking effort."""

    metadata = context.metadata or {}
    updates: dict[str, object] = {}
    rationales = list(decision.rationale_codes)
    effort = metadata.get("explicit_reasoning_effort")
    if isinstance(effort, str) and effort in {"medium", "high", "max"}:
        updates["reasoning_effort"] = effort
        rationales.append(f"recovery_reasoning_effort_{effort}")
    if metadata.get("explicit_thinking_mode") == "disabled":
        updates["thinking_mode"] = ThinkingMode.DISABLED
        updates["reasoning_effort"] = None
        rationales.append("recovery_thinking_disabled")
    max_out = metadata.get("max_output_tokens_override")
    if isinstance(max_out, int) and max_out > 0 and decision.model_name:
        model_config = policy.model_config_for(decision.model_name)
        safety = max(
            policy.safety_margin_tokens,
            math.ceil(model_config.context_window * policy.safety_margin_fraction),
        )
        # Keep enough room for the estimated input.
        ceiling = max(
            1024,
            model_config.context_window - safety - max(context.input_token_estimate, 1),
        )
        bounded = min(max_out, ceiling)
        updates["max_output_tokens"] = bounded
        updates["effective_input_limit"] = (
            model_config.context_window - bounded - safety
        )
        rationales.append("recovery_output_reserve")
    if metadata.get("strict_no_recovery"):
        updates["max_retries"] = 0
        rationales.append("strict_no_recovery")
    if metadata.get("recovery_branch"):
        rationales.append(f"recovery_{metadata['recovery_branch']}")
        updates["route_override"] = True
        updates["override_reason"] = str(metadata.get("recovery_branch"))
    if not updates:
        return decision
    rationale_codes = list(dict.fromkeys([*rationales, *decision.rationale_codes]))
    updates["rationale_codes"] = rationale_codes
    updates["route_reason_codes"] = list(rationale_codes)
    return decision.model_copy(update=updates)


def procedure_branch_complexity_score(
    context: TaskContext,
) -> tuple[int, list[str]]:
    """Score only explicit procedure-branch complexity signals."""

    score = 0
    reasons: list[str] = []
    branch_count = int(
        context.metadata.get(
            "branch_count",
            context.metadata.get("procedure_branch_count", 0),
        )
    )
    signals: tuple[tuple[bool, int, str], ...] = (
        (context.has_cross_page_context, 2, "procedure_cross_page"),
        (branch_count >= 3, 2, "procedure_three_or_more_branches"),
        (context.has_conflicting_values, 2, "procedure_conflicting_values"),
        (
            context.has_multiple_candidate_links,
            2,
            "procedure_multiple_candidate_links",
        ),
        (
            bool(context.metadata.get("shared_step_inheritance")),
            1,
            "procedure_shared_step_inheritance",
        ),
        (
            bool(context.metadata.get("condition_inheritance")),
            1,
            "procedure_condition_inheritance",
        ),
        (
            bool(context.metadata.get("sample_scope_ambiguous")),
            1,
            "procedure_sample_scope_ambiguous",
        ),
    )
    for enabled, points, reason in signals:
        if enabled:
            score += points
            reasons.append(reason)
    return score, reasons


def _procedure_escalation_reasons(
    context: TaskContext,
    score: int,
) -> list[str]:
    reasons: list[str] = []
    metadata = context.metadata
    if score >= 5:
        reasons.append("procedure_complexity_score_threshold")
    if context.risk_level == RiskLevel.CRITICAL:
        reasons.append("procedure_critical_risk")
    if metadata.get("shared_step_inheritance_complexity") == "high":
        reasons.append("procedure_high_shared_inheritance")
    if metadata.get("explicit_reasoning_effort") == "max":
        reasons.append("procedure_explicit_max")
    for key, reason in (
        ("pro_high_pydantic_failed", "procedure_pro_high_pydantic_failure"),
        ("pro_high_gold_failed", "procedure_pro_high_gold_failure"),
        ("pro_high_evidence_failed", "procedure_pro_high_evidence_failure"),
        ("pro_high_ambiguous", "procedure_pro_high_ambiguous"),
    ):
        if metadata.get(key):
            reasons.append(reason)
    return reasons


def _requires_pro_high(context: TaskContext) -> bool:
    return any(
        (
            context.has_cross_page_context,
            context.has_cross_table_context,
            context.has_multiple_candidate_links,
            context.has_ambiguous_fields,
            context.has_validation_failures,
            context.has_conflicting_values,
            context.risk_level == RiskLevel.HIGH,
        )
    )


def _pro_rationales(context: TaskContext) -> list[str]:
    rationales: list[str] = []
    if context.has_cross_page_context:
        rationales.append("cross_page_reasoning")
    if context.has_cross_table_context:
        rationales.append("cross_table_reasoning")
    if context.has_multiple_candidate_links or context.has_ambiguous_fields:
        rationales.append("ambiguous_relationship")
    if context.has_validation_failures:
        rationales.append("validation_failure_escalation")
    if context.has_conflicting_values:
        rationales.append("ambiguous_relationship")
    if context.risk_level == RiskLevel.HIGH:
        rationales.append("critical_evidence_audit")
    return list(dict.fromkeys(rationales)) or ["ambiguous_relationship"]


def _decision(
    context: TaskContext,
    policy: RoutingPolicy,
    profile: RouteProfile,
    rationales: list[str],
) -> RouteDecision:
    model_name = policy.flash_model if profile.tier == ModelTier.FLASH else policy.pro_model
    model_config = policy.model_config_for(model_name)
    safety_margin = max(
        policy.safety_margin_tokens,
        math.ceil(model_config.context_window * policy.safety_margin_fraction),
    )
    effective_input_limit = model_config.context_window - profile.max_output_tokens - safety_margin
    if effective_input_limit <= 0:
        raise ValueError(
            f"Route {context.task_type.value} reserves the entire model context window."
        )
    return RouteDecision(
        task_type=context.task_type,
        provider="deepseek",
        model_tier=profile.tier,
        model_name=model_name,
        thinking_mode=profile.thinking,
        reasoning_effort=profile.reasoning_effort,
        max_output_tokens=profile.max_output_tokens,
        timeout_seconds=profile.timeout_seconds,
        max_retries=profile.max_retries,
        max_concurrency=profile.max_concurrency,
        response_format=profile.response_format,
        allow_model_fallback=policy.allow_model_fallback,
        cache_enabled=profile.cache_enabled,
        routing_policy_version=policy.version,
        rationale_codes=rationales,
        route_reason_codes=rationales,
        configured_model_alias=model_config.alias,
        model_context_window=model_config.context_window,
        safety_margin_tokens=safety_margin,
        effective_input_limit=effective_input_limit,
        soft_input_target_tokens=profile.soft_input_target_tokens,
    )


def _no_model(
    context: TaskContext,
    policy: RoutingPolicy,
    *,
    provider: str,
    rationale: str,
) -> RouteDecision:
    return RouteDecision(
        task_type=context.task_type,
        provider=provider,
        model_tier=ModelTier.NONE,
        model_name=None,
        thinking_mode=ThinkingMode.DISABLED,
        reasoning_effort=None,
        max_output_tokens=0,
        timeout_seconds=1,
        max_retries=0,
        max_concurrency=1,
        response_format=None,
        allow_model_fallback=False,
        cache_enabled=False,
        routing_policy_version=policy.version,
        rationale_codes=[rationale],
    )


def _flash_simple_profile(base: RouteProfile) -> RouteProfile:
    return base.model_copy(
        update={
            "tier": ModelTier.FLASH,
            "thinking": ThinkingMode.DISABLED,
            "reasoning_effort": None,
            "max_output_tokens": min(base.max_output_tokens, 8192),
            "timeout_seconds": min(base.timeout_seconds, 150),
            "max_retries": 2,
            "max_concurrency": 2,
        }
    )


def _flash_thinking_profile() -> RouteProfile:
    return RouteProfile(
        tier=ModelTier.FLASH,
        thinking=ThinkingMode.ENABLED,
        reasoning_effort="high",
        max_output_tokens=8192,
        timeout_seconds=180,
        max_retries=2,
        max_concurrency=1,
    )


def _pro_high_profile(base: RouteProfile) -> RouteProfile:
    return base.model_copy(
        update={
            "tier": ModelTier.PRO,
            "thinking": ThinkingMode.ENABLED,
            "reasoning_effort": "high",
            # Reasoning tokens share the completion budget; keep headroom for JSON.
            "max_output_tokens": max(base.max_output_tokens, 24576),
            "timeout_seconds": max(base.timeout_seconds, 240),
            "max_retries": 2,
            "max_concurrency": 1,
        }
    )


def _pro_medium_profile(base: RouteProfile) -> RouteProfile:
    return base.model_copy(
        update={
            "tier": ModelTier.PRO,
            "thinking": ThinkingMode.ENABLED,
            "reasoning_effort": "medium",
            "max_output_tokens": min(base.max_output_tokens, 8192),
            "timeout_seconds": max(base.timeout_seconds, 180),
            "max_retries": 1,
            "max_concurrency": 1,
        }
    )


def _completeness_pro_high_profile(base: RouteProfile) -> RouteProfile:
    return base.model_copy(
        update={
            "tier": ModelTier.PRO,
            "thinking": ThinkingMode.ENABLED,
            "reasoning_effort": "high",
            "max_output_tokens": min(base.max_output_tokens, 8192),
            "timeout_seconds": max(base.timeout_seconds, 240),
            "max_retries": 1,
            "max_concurrency": 1,
        }
    )


def _procedure_pro_high_profile(base: RouteProfile) -> RouteProfile:
    return base.model_copy(
        update={
            "tier": ModelTier.PRO,
            "thinking": ThinkingMode.ENABLED,
            "reasoning_effort": "high",
            "max_output_tokens": min(base.max_output_tokens, 8192),
            "timeout_seconds": max(base.timeout_seconds, 240),
            "max_retries": 1,
            "max_concurrency": 1,
        }
    )


def _pro_max_profile() -> RouteProfile:
    return RouteProfile(
        tier=ModelTier.PRO,
        thinking=ThinkingMode.ENABLED,
        reasoning_effort="max",
        max_output_tokens=24576,
        timeout_seconds=300,
        max_retries=1,
        max_concurrency=1,
    )


def _profile_from_decision(decision: RouteDecision) -> RouteProfile:
    return RouteProfile(
        tier=decision.model_tier,
        thinking=decision.thinking_mode,
        reasoning_effort=decision.reasoning_effort,
        max_output_tokens=decision.max_output_tokens,
        timeout_seconds=decision.timeout_seconds,
        max_retries=decision.max_retries,
        max_concurrency=decision.max_concurrency,
        response_format=decision.response_format,
        cache_enabled=decision.cache_enabled,
    )
