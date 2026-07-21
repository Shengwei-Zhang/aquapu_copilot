"""Dry-run representative pilot routes; real API use is doubly opt-in."""

import argparse
import json

from pydantic import BaseModel

from backend.core.config import Settings
from backend.llm.mock_client import MockLLMClient
from backend.llm.routing import create_deepseek_router, create_routed_executor
from backend.llm.routing.executor import generate_routing_report
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext
from backend.llm.routing.task_types import TaskType


class _SmokeResponse(BaseModel):
    status: str


def main() -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--real", action="store_true")
    args = parser.parse_args()
    settings = Settings()
    scenarios = _pilot_scenarios()
    if not args.real:
        router = create_deepseek_router(settings)
        executor = create_routed_executor(
            settings,
            provider=MockLLMClient(
                {"_SmokeResponse": _SmokeResponse(status="dry_run")}
            ),
        )
        for name, context in scenarios:
            decision = router.route(context)
            result = executor.execute(
                context=context,
                messages=[
                    {"role": "system", "content": "Dry-run route validation."},
                    {"role": "user", "content": name},
                ],
                response_model=_SmokeResponse,
                prompt_version="routing-dry-run-v1",
                schema_version="routing-smoke-v1",
            )
            print(
                json.dumps(
                    {
                        "scenario": name,
                        "document_id": context.document_id,
                        "provider": decision.provider,
                        "model": decision.model_name,
                        "thinking": decision.thinking_mode.value,
                        "reasoning_effort": decision.reasoning_effort,
                        "rationale_codes": decision.rationale_codes,
                        "validation_status": result.validation_status,
                    },
                    ensure_ascii=False,
                )
            )
        generate_routing_report(
            settings.deepseek_routing_usage_path,
            json_path=settings.deepseek_routing_report_json_path,
            markdown_path=settings.deepseek_routing_report_markdown_path,
        )
        return 0
    if not settings.deepseek_enable_real_api_tests or not settings.deepseek_api_key:
        raise SystemExit(
            "--real requires DEEPSEEK_ENABLE_REAL_API_TESTS=true and DEEPSEEK_API_KEY."
        )
    executor = create_routed_executor(settings)
    context = scenarios[0][1]
    result = executor.execute(
        context=context,
        messages=[
            {
                "role": "system",
                "content": "Return one JSON object with status set to ok.",
            },
            {"role": "user", "content": "Routing smoke test; no document content."},
        ],
        response_model=_SmokeResponse,
        prompt_version="routing-smoke-v1",
        schema_version="routing-smoke-v1",
    )
    print(result.model_dump_json())
    return 0


def _pilot_scenarios() -> list[tuple[str, TaskContext]]:
    chinese_id = "LIT-BF8CB545F1A3"
    english_id = "LIT-BCAE462C8926"
    return [
        (
            "metadata",
            TaskContext(
                task_type=TaskType.METADATA_EXTRACTION,
                document_id=chinese_id,
                language="zh",
            ),
        ),
        (
            "table_semantics",
            TaskContext(
                task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                document_id=english_id,
                language="en",
                table_count=1,
            ),
        ),
        (
            "exact_wpu_cross_table_link",
            TaskContext(
                task_type=TaskType.CROSS_TABLE_LINKING,
                document_id=chinese_id,
                table_count=2,
                has_cross_table_context=True,
                metadata={"deterministic_match_available": True},
            ),
        ),
        (
            "dmpa_series_definition",
            TaskContext(
                task_type=TaskType.EXPERIMENT_SERIES_DEFINITION,
                document_id=chinese_id,
                table_count=2,
                has_cross_table_context=True,
            ),
        ),
        (
            "psa_procedure_branches",
            TaskContext(
                task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
                document_id=english_id,
                complexity=TaskComplexity.CRITICAL,
                risk_level=RiskLevel.HIGH,
                metadata={"procedure_branch_count": 2},
            ),
        ),
        (
            "unit_normalization",
            TaskContext(
                task_type=TaskType.DETERMINISTIC_VALIDATION,
                document_id=chinese_id,
            ),
        ),
        (
            "final_evidence_audit",
            TaskContext(
                task_type=TaskType.FINAL_MACHINE_AUDIT,
                document_id=english_id,
                risk_level=RiskLevel.CRITICAL,
            ),
        ),
        (
            "unprocessed_flowchart",
            TaskContext(
                task_type=TaskType.PROCEDURE_EXTRACTION,
                document_id=chinese_id,
                requires_visual_input=True,
            ),
        ),
    ]


if __name__ == "__main__":
    raise SystemExit(main())
