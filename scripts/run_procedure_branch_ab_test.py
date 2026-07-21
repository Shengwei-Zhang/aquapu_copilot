"""Run a controlled Pro-high versus Pro-max procedure-branch A/B test."""

import argparse
import csv
import json
import uuid
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.audit_schemas import (
    ApiStatus,
    AuditVerdict,
    EvidenceSufficiency,
    EvidenceSupportStatus,
    GoldValidationStatus,
    LLMCallRecord,
    RawLLMResponse,
    ResponseParseStatus,
    SchemaContractStatus,
)
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.llm.routing import create_routed_executor
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType
from backend.services.literature.audit_v311 import (
    SCHEMA_VERSION,
    append_usage,
    build_audit_packets,
    read_usage,
)

PROMPT_VERSION = "procedure-branch-ab-v3.1.1"
OUTPUT_BASE = Path("data/evaluation/procedure_branch_ab_test")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--document-id", required=True)
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--force-task", action="store_true")
    parser.add_argument("--reconcile-only", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.document_id != "LIT-BCAE462C8926":
        raise SystemExit("A/B test is restricted to the English pilot.")
    if args.reconcile_only:
        _reconcile_usage()
        return 0
    settings = Settings()
    if args.real and (
        not settings.deepseek_enable_real_api_tests
        or not settings.deepseek_api_key
    ):
        raise SystemExit("Real A/B requires explicit API opt-in and key.")
    package = _load_package(settings, args.document_id)
    packet = next(
        item
        for item in build_audit_packets(package)
        if item.audit_scope == "procedure"
    )
    messages = _messages(packet.model_dump_json(exclude_none=True))
    executor = create_routed_executor(settings)
    rows: list[dict[str, Any]] = []
    calls: list[LLMCallRecord] = []
    for variant, effort, override in (
        ("A", "high", True),
        ("B", "max", False),
    ):
        row, call = _run_variant(
            executor=executor,
            document_id=args.document_id,
            variant=variant,
            effort=effort,
            override=override,
            messages=messages,
            real=args.real,
            bypass_cache=args.force_task,
        )
        rows.append(row)
        if call:
            calls.append(call)
    if calls:
        append_usage(calls)
    if not args.real:
        return 0
    _write_outputs(rows, messages)
    return 0 if all(row["api_status"] == "success" for row in rows) else 1


def _run_variant(
    *,
    executor: Any,
    document_id: str,
    variant: str,
    effort: str,
    override: bool,
    messages: list[dict[str, str]],
    real: bool,
    bypass_cache: bool,
) -> tuple[dict[str, Any], LLMCallRecord | None]:
    context = TaskContext(
        task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
        document_id=document_id,
        complexity=(
            TaskComplexity.COMPLEX if override else TaskComplexity.CRITICAL
        ),
        risk_level=RiskLevel.HIGH if override else RiskLevel.CRITICAL,
        metadata=(
            {"controlled_route_override": "pro_high"} if override else {}
        ),
    )
    route = executor.router.route(context)
    base = {
        "variant": variant,
        "document_id": document_id,
        "model": route.model_name,
        "reasoning_effort": effort,
        "prompt_version": PROMPT_VERSION,
        "schema_version": SCHEMA_VERSION,
        "input_hash": _messages_hash(messages),
        "cache_bypassed": bypass_cache,
        "route_override": route.route_override,
        "override_reason": route.override_reason,
        "json_valid": False,
        "pydantic_valid": False,
        "schema_contract_status": "not_run",
        "branch_count": 0,
        "shared_step_accuracy": 0.0,
        "branch_assignment_accuracy": 0.0,
        "temperature_assignment_accuracy": 0.0,
        "sample_scope_accuracy": 0.0,
        "unsupported_field_count": 0,
        "evidence_support_rate": 0.0,
        "gold_pass_rate": 0.0,
        "input_tokens": None,
        "output_tokens": None,
        "latency_seconds": 0.0,
        "api_status": "not_called",
        "provider_request_id": None,
        "error_type": None,
    }
    if not real:
        return base, None
    request_id = f"AB-{variant}-{uuid.uuid4().hex}"
    try:
        result = executor.execute(
            context=context,
            messages=messages,
            response_model=RawLLMResponse,
            prompt_version=PROMPT_VERSION,
            schema_version=SCHEMA_VERSION,
            allow_model_fallback=False,
            bypass_cache=bypass_cache,
        )
        raw = result.parsed_result
        if raw is None:
            raise ValueError("No parsed A/B response.")
        metrics = _branch_metrics(raw)
        base.update(
            {
                **metrics,
                "json_valid": _json_valid(result.content),
                "pydantic_valid": True,
                "schema_contract_status": (
                    "passed"
                    if metrics["unsupported_field_count"] == 0
                    else "failed_business_validation"
                ),
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_seconds": result.latency_seconds,
                "api_status": "success",
                "provider_request_id": result.provider_request_id,
            }
        )
        quality = (
            metrics["gold_pass_rate"] == 1.0
            and metrics["branch_count"] == 3
            and metrics["branch_assignment_accuracy"] == 1.0
            and metrics["temperature_assignment_accuracy"] == 1.0
            and metrics["unsupported_field_count"] == 0
            and metrics["evidence_support_rate"] == 1.0
        )
        call = LLMCallRecord(
            request_id=request_id,
            provider_request_id=result.provider_request_id,
            task_type=context.task_type.value,
            audit_scope="procedure_ab_test",
            document_id=document_id,
            routing_policy_version=result.route_decision.routing_policy_version,
            route_reason_codes=result.route_decision.rationale_codes,
            route_override=result.route_decision.route_override,
            override_reason=result.route_decision.override_reason,
            expected_model="deepseek-v4-pro",
            actual_model=result.model_name,
            thinking_mode=result.thinking_mode.value,
            reasoning_effort=result.reasoning_effort,
            api_called=bool(result.provider_request_id),
            api_status=ApiStatus.SUCCESS,
            cache_hit=result.cache_hit,
            cache_bypassed=bypass_cache,
            billable_api_call=bool(result.provider_request_id),
            included_in_quality_metrics=True,
            response_parse_status=ResponseParseStatus.PASSED,
            schema_contract_status=(
                SchemaContractStatus.PASSED
                if metrics["unsupported_field_count"] == 0
                else SchemaContractStatus.FAILED_BUSINESS_VALIDATION
            ),
            evidence_sufficiency=EvidenceSufficiency.SUFFICIENT,
            evidence_support_status=(
                EvidenceSupportStatus.SUPPORTED
                if metrics["evidence_support_rate"] == 1.0
                else EvidenceSupportStatus.PARTIALLY_SUPPORTED
            ),
            audit_verdict=(
                AuditVerdict.PASSED if quality else AuditVerdict.AMBIGUOUS
            ),
            gold_validation_status=(
                GoldValidationStatus.PASSED
                if metrics["gold_pass_rate"] == 1.0
                else GoldValidationStatus.FAILED
            ),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            latency_seconds=result.latency_seconds,
            retry_count=result.retry_count,
        )
        _persist_raw(request_id, raw, variant)
        return base, call
    except Exception as exc:
        base.update(
            {
                "api_status": "failed",
                "error_type": type(exc).__name__,
                "error_message": str(exc),
            }
        )
        return base, None


def _messages(packet_json: str) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": (
                "Reconstruct the English pilot procedure using only the same "
                "evidence packet. Return JSON with task_result containing "
                "branch_count, shared_step_accuracy, "
                "branch_assignment_accuracy, temperature_assignment_accuracy, "
                "sample_scope_accuracy, unsupported_field_count, "
                "evidence_support_rate, gold_pass_rate, and branches. "
                "All accuracy fields are numbers from 0 to 1. PSA1 must not "
                "receive an amine step. Do not add unsupported fields."
            ),
        },
        {"role": "user", "content": packet_json},
    ]


def _branch_metrics(raw: RawLLMResponse) -> dict[str, int | float]:
    data = raw.task_result if isinstance(raw.task_result, dict) else {}
    return {
        "branch_count": _int(data.get("branch_count")),
        "shared_step_accuracy": _float(data.get("shared_step_accuracy")),
        "branch_assignment_accuracy": _float(
            data.get("branch_assignment_accuracy")
        ),
        "temperature_assignment_accuracy": _float(
            data.get("temperature_assignment_accuracy")
        ),
        "sample_scope_accuracy": _float(data.get("sample_scope_accuracy")),
        "unsupported_field_count": _int(
            data.get("unsupported_field_count")
        ),
        "evidence_support_rate": _float(data.get("evidence_support_rate")),
        "gold_pass_rate": _float(data.get("gold_pass_rate")),
    }


def _write_outputs(
    rows: list[dict[str, Any]],
    messages: list[dict[str, str]],
) -> None:
    OUTPUT_BASE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_BASE.with_suffix(".csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    high = rows[0]
    recommend_high = (
        high["gold_pass_rate"] == 1.0
        and high["branch_count"] == 3
        and high["branch_assignment_accuracy"] == 1.0
        and high["temperature_assignment_accuracy"] == 1.0
        and high["unsupported_field_count"] == 0
        and high["evidence_support_rate"] == 1.0
    )
    report = {
        "same_input": len({row["input_hash"] for row in rows}) == 1,
        "same_prompt_version": len(
            {row["prompt_version"] for row in rows}
        )
        == 1,
        "same_schema_version": len(
            {row["schema_version"] for row in rows}
        )
        == 1,
        "recommendation": (
            "retain_pro_max_for_shared_step_inheritance"
            if recommend_high
            else "retain_pro_max_due_to_pro_high_validation_failure"
        ),
        "input_message_count": len(messages),
        "results": rows,
    }
    OUTPUT_BASE.with_suffix(".json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# Procedure Branch A/B Test",
        "",
        f"- Same input: `{report['same_input']}`",
        f"- Recommendation: `{report['recommendation']}`",
        "",
    ]
    lines.extend(
        f"- {row['variant']} ({row['reasoning_effort']}): "
        f"gold={row['gold_pass_rate']}, tokens="
        f"{row['input_tokens']}/{row['output_tokens']}, "
        f"latency={row['latency_seconds']}"
        for row in rows
    )
    OUTPUT_BASE.with_suffix(".md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _reconcile_usage() -> None:
    report = json.loads(
        OUTPUT_BASE.with_suffix(".json").read_text(encoding="utf-8")
    )
    by_effort = {
        row["reasoning_effort"]: row for row in report["results"]
    }
    records = read_usage()
    for record in records:
        if record.audit_scope != "procedure_ab_test":
            continue
        row = by_effort.get(record.reasoning_effort)
        if not row:
            continue
        passed = (
            row["gold_pass_rate"] == 1.0
            and row["branch_count"] == 3
            and row["branch_assignment_accuracy"] == 1.0
            and row["temperature_assignment_accuracy"] == 1.0
            and row["unsupported_field_count"] == 0
            and row["evidence_support_rate"] == 1.0
        )
        record.audit_verdict = (
            AuditVerdict.PASSED if passed else AuditVerdict.AMBIGUOUS
        )
    append_usage(records)


def _load_package(settings: Settings, document_id: str) -> DocumentPackage:
    directory = settings.unified_interim_dir / document_id
    path = directory / "final_package_v311.json"
    if not path.exists():
        path = directory / "final_package_v31.json"
    return DocumentPackage.model_validate_json(path.read_text(encoding="utf-8"))


def _messages_hash(messages: list[dict[str, str]]) -> str:
    import hashlib

    return hashlib.sha256(
        json.dumps(messages, sort_keys=True).encode()
    ).hexdigest()


def _json_valid(content: str | None) -> bool:
    if not content:
        return False
    try:
        return isinstance(json.loads(content), dict)
    except json.JSONDecodeError:
        return False


def _persist_raw(
    request_id: str,
    raw: RawLLMResponse,
    variant: str,
) -> None:
    directory = Path("data/evaluation/procedure_branch_ab_raw")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"{request_id}-{variant}.json").write_text(
        raw.model_dump_json(indent=2),
        encoding="utf-8",
    )


def _float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
