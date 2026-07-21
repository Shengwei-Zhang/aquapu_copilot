"""Validate DeepSeek routes on bounded gold tasks; real calls require double opt-in."""

import argparse
import csv
import json
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.routing import create_deepseek_router, create_routed_executor
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType


class GoldRouteResponse(BaseModel):
    status: str
    validation_result: str


SCENARIOS = {
    TaskType.TABLE_SEMANTIC_CLASSIFICATION: (
        "flash/non-thinking",
        TaskContext(
            task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
            document_id="LIT-BCAE462C8926",
            complexity=TaskComplexity.SIMPLE,
            table_count=1,
        ),
        "Classify a table whose columns are sample code and relative molar composition.",
    ),
    TaskType.EXPERIMENT_SERIES_DEFINITION: (
        "pro/high",
        TaskContext(
            task_type=TaskType.EXPERIMENT_SERIES_DEFINITION,
            document_id="LIT-BF8CB545F1A3",
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.HIGH,
            table_count=2,
            has_cross_table_context=True,
        ),
        "Validate that Tables 3.7 and 3.8 describe one WPU6-WPU10 DMPA series.",
    ),
    TaskType.TEST_METHOD_EXTRACTION: (
        "pro/high",
        TaskContext(
            task_type=TaskType.TEST_METHOD_EXTRACTION,
            document_id="LIT-BCAE462C8926",
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.HIGH,
            has_cross_page_context=True,
        ),
        "Extract the scoped loop-tack method without borrowing another standard.",
    ),
    TaskType.PROCEDURE_BRANCH_RECONSTRUCTION: (
        "pro/max",
        TaskContext(
            task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
            document_id="LIT-BCAE462C8926",
            complexity=TaskComplexity.CRITICAL,
            risk_level=RiskLevel.CRITICAL,
            has_cross_page_context=True,
        ),
        "Validate PSA1 BDO and PSA2-PSA4 partial-BDO/amine procedure branches.",
    ),
    TaskType.MATERIAL_ROLE_CLASSIFICATION: (
        "flash/non-thinking",
        TaskContext(
            task_type=TaskType.MATERIAL_ROLE_CLASSIFICATION,
            document_id="LIT-BF8CB545F1A3",
            complexity=TaskComplexity.SIMPLE,
            risk_level=RiskLevel.LOW,
        ),
        "Classify HCl and bromophenol blue as test reagents, not formulation materials.",
    ),
    TaskType.FINAL_MACHINE_AUDIT: (
        "pro/max",
        TaskContext(
            task_type=TaskType.FINAL_MACHINE_AUDIT,
            document_id="LIT-BF8CB545F1A3",
            complexity=TaskComplexity.CRITICAL,
            risk_level=RiskLevel.CRITICAL,
            has_cross_page_context=True,
            has_cross_table_context=True,
        ),
        "Audit a bounded list of machine and gold checks; return no new facts.",
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--real", action="store_true")
    parser.add_argument("--force-task", action="append", default=[])
    parser.add_argument("--task-list")
    parser.add_argument("--document-id")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    settings = Settings()
    selected = _selected_scenarios(args)
    if args.real and (not settings.deepseek_enable_real_api_tests or not settings.deepseek_api_key):
        raise SystemExit("--real requires DEEPSEEK_ENABLE_REAL_API_TESTS=true and DEEPSEEK_API_KEY")
    router = create_deepseek_router(settings)
    executor = create_routed_executor(settings) if args.real else None
    rows: list[dict[str, Any]] = []
    forced = set(args.force_task)
    for task_type, (expected, context, prompt) in selected.items():
        decision = router.route(context)
        row: dict[str, Any] = {
            "task_type": task_type.value,
            "expected_route": expected,
            "actual_route": _route_name(decision),
            "model": decision.model_name,
            "thinking_mode": decision.thinking_mode.value,
            "reasoning_effort": decision.reasoning_effort,
            "cache_bypassed": task_type.value in forced,
            "success": _route_name(decision) == expected,
            "latency": 0.0,
            "input_tokens": None,
            "output_tokens": None,
            "validation_result": "route_only",
            "error": None,
        }
        if executor is not None:
            started = time.perf_counter()
            try:
                prompt_version = "deepseek-gold-route-v1"
                if task_type.value in forced:
                    prompt_version += f"-forced-{uuid.uuid4().hex}"
                result = executor.execute(
                    context=context,
                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "Validate only the supplied bounded task. Return "
                                '{"status":"ok","validation_result":"passed"}.'
                            ),
                        },
                        {"role": "user", "content": prompt},
                    ],
                    response_model=GoldRouteResponse,
                    prompt_version=prompt_version,
                    schema_version="deepseek-gold-route-response-v1",
                )
                row.update(
                    {
                        "success": (
                            _route_name(decision) == expected
                            and result.validation_status == "validated"
                        ),
                        "latency": result.latency_seconds,
                        "input_tokens": result.input_tokens,
                        "output_tokens": result.output_tokens,
                        "validation_result": result.validation_status,
                        "cache_bypassed": (task_type.value in forced and not result.cache_hit),
                    }
                )
            except Exception as exc:
                row.update(
                    {
                        "success": False,
                        "latency": time.perf_counter() - started,
                        "validation_result": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        rows.append(row)
    _write_outputs(rows, Path("data/evaluation"))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))
    return 0 if all(row["success"] for row in rows) else 1


def _selected_scenarios(
    args: argparse.Namespace,
) -> dict[TaskType, tuple[str, TaskContext, str]]:
    selected_types = set(SCENARIOS)
    if args.task_list:
        selected_types &= {TaskType(value.strip()) for value in args.task_list.split(",")}
    if args.document_id:
        selected_types = {
            task_type
            for task_type in selected_types
            if SCENARIOS[task_type][1].document_id == args.document_id
        }
    return {
        task_type: SCENARIOS[task_type] for task_type in SCENARIOS if task_type in selected_types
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


def _write_outputs(rows: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "deepseek_gold_route_validation.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else [])
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# DeepSeek Gold Route Validation",
        "",
        "No document-wide PDF content is sent by this script.",
        "",
    ]
    lines.extend(
        f"- {row['task_type']}: expected `{row['expected_route']}`, "
        f"actual `{row['actual_route']}`, success `{row['success']}`"
        for row in rows
    )
    (output_dir / "deepseek_gold_route_validation.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    raise SystemExit(main())
