"""Bounded dry-run and real-API validation for v3.1 DeepSeek routes."""

import argparse
import csv
import json
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.routing import create_deepseek_router, create_routed_executor
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType

CHINESE_ID = "LIT-BF8CB545F1A3"
ENGLISH_ID = "LIT-BCAE462C8926"
REAL_FIELDS = (
    "request_id",
    "provider_request_id",
    "document_id",
    "task_type",
    "expected_route",
    "actual_route",
    "api_called",
    "cache_hit",
    "cache_bypassed",
    "expected_model",
    "actual_model",
    "thinking_mode",
    "reasoning_effort",
    "input_tokens",
    "output_tokens",
    "latency_seconds",
    "json_valid",
    "pydantic_valid",
    "gold_assertions_passed",
    "evidence_supported",
    "error_type",
    "error_message",
)


class ValidationResponse(BaseModel):
    task_result: Any
    gold_assertions_passed: bool
    evidence_supported: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--real", action="store_true")
    parser.add_argument("--force-task", action="store_true")
    parser.add_argument("--document-id")
    parser.add_argument("--task")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = Settings()
    if args.real and (
        not settings.deepseek_enable_real_api_tests
        or not settings.deepseek_api_key
    ):
        raise SystemExit(
            "--real requires DEEPSEEK_ENABLE_REAL_API_TESTS=true and "
            "DEEPSEEK_API_KEY"
        )
    router = create_deepseek_router(settings)
    executor = create_routed_executor(settings) if args.real else None
    rows: list[dict[str, Any]] = []
    for scenario in _selected_scenarios(args):
        context = scenario["context"]
        if scenario["deterministic"]:
            row = _dry_row(
                scenario,
                "deterministic/caption-rule",
                None,
            )
        else:
            decision = router.route(context)
            row = _dry_row(
                scenario,
                _route_name(decision),
                decision.model_name,
            )
            if executor is not None:
                row = _execute_real(
                    executor=executor,
                    scenario=scenario,
                    row=row,
                    force_task=args.force_task,
                )
        rows.append(row)
    if args.real:
        aggregate = _append_real_rows(rows)
        _write_real_outputs(aggregate)
    else:
        _write_dry_outputs(rows)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    return 0 if rows and all(row["success"] for row in rows) else 1


def _selected_scenarios(args: argparse.Namespace) -> list[dict[str, Any]]:
    scenarios = _scenarios()
    if args.real and not args.task:
        scenarios = [
            item
            for item in scenarios
            if item["task_type"]
            in {
                TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                TaskType.MATERIAL_ROLE_CLASSIFICATION,
                TaskType.EXPERIMENT_SERIES_DEFINITION,
                TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
                TaskType.FINAL_MACHINE_AUDIT,
            }
        ]
    return [
        item
        for item in scenarios
        if (not args.task or item["task_type"].value == args.task)
        and (
            not args.document_id
            or item["context"].document_id == args.document_id
        )
    ]


def _scenarios() -> list[dict[str, Any]]:
    return [
        _scenario(
            TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            CHINESE_ID,
            "flash/non-thinking",
            TaskComplexity.SIMPLE,
            (
                "Evidence from Chinese Table 3.5: sample columns WPU1-WPU5; "
                "the independent row is R value with values "
                "1.1, 1.2, 1.3, 1.4, 1.5. Classify the table semantics and "
                "state whether samples are columns and R value is the "
                "independent variable."
            ),
        ),
        _scenario(
            TaskType.MATERIAL_ROLE_CLASSIFICATION,
            ENGLISH_ID,
            "flash/non-thinking",
            TaskComplexity.SIMPLE,
            (
                "Evidence: DBTDL was used as catalyst; MEK adjusted "
                "prepolymer viscosity; TEA neutralized carboxyl groups; "
                "water dispersed the polymer. Classify each material role."
            ),
        ),
        _scenario(
            TaskType.FIGURE_CLASSIFICATION,
            CHINESE_ID,
            "deterministic/caption-rule",
            TaskComplexity.DETERMINISTIC,
            "Caption: WPU胶膜样品红外光谱. Classify the figure.",
            deterministic=True,
            metadata={"deterministic_match_available": True},
        ),
        _scenario(
            TaskType.FIGURE_CLASSIFICATION,
            ENGLISH_ID,
            "flash/non-thinking",
            TaskComplexity.SIMPLE,
            (
                "Ambiguous caption: structure and swelling condition of "
                "four WPU-PSAs. Choose the best figure type."
            ),
            has_ambiguous_fields=True,
        ),
        _scenario(
            TaskType.EXPERIMENT_SERIES_DEFINITION,
            CHINESE_ID,
            "pro/high",
            TaskComplexity.COMPLEX,
            (
                "Evidence: Table 3.5 maps WPU1-WPU5 to R values "
                "1.1-1.5 while keeping the base WPU procedure shared. "
                "Define one experiment series, its independent variable, "
                "levels, and sample membership. Do not infer missing values."
            ),
            risk_level=RiskLevel.HIGH,
            has_cross_table_context=True,
        ),
        _scenario(
            TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
            ENGLISH_ID,
            "pro/max",
            TaskComplexity.CRITICAL,
            (
                "Evidence: PSA1 receives BDO then water. PSA2-PSA4 receive "
                "partial BDO, then an aqueous solution of EDA, AEEA, or ODA "
                "respectively, then water. Reconstruct the common procedure "
                "and two branches without assigning an amine step to PSA1."
            ),
            risk_level=RiskLevel.CRITICAL,
        ),
        _scenario(
            TaskType.FINAL_MACHINE_AUDIT,
            CHINESE_ID,
            "pro/max",
            TaskComplexity.CRITICAL,
            (
                "Audit only these supplied assertions: WPU1-WPU5 map to "
                "R=1.1-1.5; explicit '少量凝胶' normalizes to slight; plain "
                "'乳白色' does not prove gel absence; FTIR peaks 1240, 840, "
                "1130, 1184 cm-1 are evidence-backed; all 85 Chinese v3.1 "
                "gold assertions passed deterministically. Report whether "
                "the assertions are internally supported. Do not invent "
                "new measurements."
            ),
            risk_level=RiskLevel.CRITICAL,
            has_cross_page_context=True,
            has_cross_table_context=True,
        ),
    ]


def _scenario(
    task_type: TaskType,
    document_id: str,
    expected_route: str,
    complexity: TaskComplexity,
    evidence: str,
    *,
    deterministic: bool = False,
    risk_level: RiskLevel = RiskLevel.LOW,
    has_cross_page_context: bool = False,
    has_cross_table_context: bool = False,
    has_ambiguous_fields: bool = False,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "task_type": task_type,
        "expected_route": expected_route,
        "evidence": evidence,
        "deterministic": deterministic,
        "context": TaskContext(
            task_type=task_type,
            document_id=document_id,
            complexity=complexity,
            risk_level=risk_level,
            has_cross_page_context=has_cross_page_context,
            has_cross_table_context=has_cross_table_context,
            has_ambiguous_fields=has_ambiguous_fields,
            metadata=metadata or {},
        ),
    }


def _execute_real(
    *,
    executor: Any,
    scenario: dict[str, Any],
    row: dict[str, Any],
    force_task: bool,
) -> dict[str, Any]:
    context = scenario["context"]
    request_id = f"V31REAL-{uuid.uuid4().hex}"
    prompt_version = "v31-real-route-validation-v1"
    if force_task:
        prompt_version += f"-forced-{uuid.uuid4().hex}"
    row.update(
        {
            "request_id": request_id,
            "cache_bypassed": force_task,
        }
    )
    try:
        result = executor.execute(
            context=context,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Perform the bounded literature task using only the "
                        "provided evidence. Return one JSON object with "
                        "task_result, gold_assertions_passed, and "
                        "evidence_supported. Set the booleans true only when "
                        "the supplied evidence supports the result."
                    ),
                },
                {"role": "user", "content": scenario["evidence"]},
            ],
            response_model=ValidationResponse,
            prompt_version=prompt_version,
            schema_version="v31-real-route-response-v1",
            allow_model_fallback=False,
        )
        json_valid = _is_json_object(result.content)
        pydantic_valid = result.parsed_result is not None
        parsed = result.parsed_result
        api_called = bool(
            not result.cache_hit and result.provider_request_id
        )
        row.update(
            {
                "provider_request_id": result.provider_request_id,
                "api_called": api_called,
                "cache_hit": result.cache_hit,
                "actual_model": result.model_name,
                "thinking_mode": result.thinking_mode.value,
                "reasoning_effort": result.reasoning_effort,
                "input_tokens": result.input_tokens,
                "output_tokens": result.output_tokens,
                "latency_seconds": result.latency_seconds,
                "json_valid": json_valid,
                "pydantic_valid": pydantic_valid,
                "gold_assertions_passed": (
                    parsed.gold_assertions_passed if parsed else False
                ),
                "evidence_supported": (
                    parsed.evidence_supported if parsed else False
                ),
                "error_type": result.error_type,
                "success": (
                    row["success"]
                    and api_called
                    and json_valid
                    and pydantic_valid
                    and bool(parsed and parsed.gold_assertions_passed)
                    and bool(parsed and parsed.evidence_supported)
                    and not result.fallback_used
                ),
            }
        )
    except Exception as exc:
        row.update(
            {
                "api_called": False,
                "cache_hit": False,
                "json_valid": False,
                "pydantic_valid": False,
                "gold_assertions_passed": False,
                "evidence_supported": False,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "success": False,
            }
        )
    return row


def _dry_row(
    scenario: dict[str, Any],
    actual_route: str,
    model: str | None,
) -> dict[str, Any]:
    context = scenario["context"]
    decision_thinking = (
        "disabled"
        if "non-thinking" in actual_route
        or actual_route.startswith("deterministic")
        else "enabled"
    )
    reasoning = (
        actual_route.split("/", 1)[1]
        if actual_route.startswith("pro/")
        else None
    )
    return {
        "request_id": None,
        "provider_request_id": None,
        "document_id": context.document_id,
        "task_type": context.task_type.value,
        "expected_route": scenario["expected_route"],
        "actual_route": actual_route,
        "api_called": False,
        "cache_hit": False,
        "cache_bypassed": False,
        "expected_model": model,
        "actual_model": model,
        "thinking_mode": decision_thinking,
        "reasoning_effort": reasoning,
        "input_tokens": None,
        "output_tokens": None,
        "latency_seconds": 0.0,
        "json_valid": None,
        "pydantic_valid": None,
        "gold_assertions_passed": None,
        "evidence_supported": None,
        "error_type": None,
        "error_message": None,
        "success": scenario["expected_route"] == actual_route,
    }


def _route_name(decision: Any) -> str:
    if decision.model_tier.value == "flash":
        suffix = (
            "non-thinking"
            if decision.thinking_mode.value == "disabled"
            else str(decision.reasoning_effort or "high")
        )
        return f"flash/{suffix}"
    return f"{decision.model_tier.value}/{decision.reasoning_effort or 'none'}"


def _is_json_object(content: str | None) -> bool:
    if not content:
        return False
    try:
        return isinstance(json.loads(content), dict)
    except json.JSONDecodeError:
        return False


def _append_real_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    path = Path("data/evaluation/deepseek_real_route_validation.json")
    existing: list[dict[str, Any]] = []
    if path.exists():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("calls"), list):
            existing = loaded["calls"]
    return [*existing, *rows]


def _write_real_outputs(rows: list[dict[str, Any]]) -> None:
    output_dir = Path("data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "deepseek_real_route_validation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REAL_FIELDS)
        writer.writeheader()
        writer.writerows(
            {field: row.get(field) for field in REAL_FIELDS} for row in rows
        )
    real_count = sum(
        row.get("api_called") is True
        and row.get("cache_hit") is False
        and bool(row.get("provider_request_id"))
        for row in rows
    )
    report = {
        "real_api_call_count": real_count,
        "expected_minimum_real_api_calls": 5,
        "all_calls_real": real_count == len(rows),
        "fallback_enabled": False,
        "formal_data_modified": False,
        "database_imported": False,
        "model_training_started": False,
        "calls": rows,
    }
    (output_dir / "deepseek_real_route_validation.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    lines = [
        "# DeepSeek v3.1 Real Route Validation",
        "",
        f"- real_api_call_count: `{real_count}`",
        "- fallback_enabled: `false`",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['task_type']} — {row['document_id']}",
                "",
                f"- Expected / actual: `{row['expected_route']}` / `{row['actual_route']}`",
                f"- Real API / cache bypassed: `{row['api_called']}` / `{row['cache_bypassed']}`",
                f"- Model: `{row['expected_model']}` / `{row['actual_model']}`",
                f"- JSON / Pydantic: `{row['json_valid']}` / `{row['pydantic_valid']}`",
                (
                    f"- Gold / evidence: "
                    f"`{row['gold_assertions_passed']}` / "
                    f"`{row['evidence_supported']}`"
                ),
                f"- Tokens in/out: `{row['input_tokens']}` / `{row['output_tokens']}`",
                f"- Latency seconds: `{row['latency_seconds']}`",
                f"- Error: `{row['error_type'] or 'none'}` {row['error_message'] or ''}",
                "",
            ]
        )
    (output_dir / "deepseek_real_route_validation.md").write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def _write_dry_outputs(rows: list[dict[str, Any]]) -> None:
    output_dir = Path("data/evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "deepseek_v31_route_validation.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# DeepSeek v3.1 Route Validation", ""]
    lines.extend(
        f"- {row['task_type']}: `{row['actual_route']}` "
        f"(expected `{row['expected_route']}`)"
        for row in rows
    )
    (output_dir / "deepseek_v31_route_validation.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
