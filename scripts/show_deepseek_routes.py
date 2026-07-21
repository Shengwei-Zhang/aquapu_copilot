"""Display DeepSeek route decisions without calling any provider."""

import argparse
import json

from backend.core.config import Settings
from backend.llm.routing import create_deepseek_router
from backend.llm.routing.models import RiskLevel, TaskContext
from backend.llm.routing.task_types import TaskType


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=[task.value for task in TaskType])
    parser.add_argument("--risk", choices=[risk.value for risk in RiskLevel], default="low")
    parser.add_argument("--cross-page", action="store_true")
    parser.add_argument("--cross-table", action="store_true")
    parser.add_argument("--ambiguous", action="store_true")
    parser.add_argument("--conflicting", action="store_true")
    parser.add_argument("--visual", action="store_true")
    parser.add_argument("--input-tokens", type=int, default=0)
    args = parser.parse_args()
    router = create_deepseek_router(Settings())
    tasks = [TaskType(args.task)] if args.task else list(TaskType)
    for task in tasks:
        decision = router.route(
            TaskContext(
                task_type=task,
                risk_level=RiskLevel(args.risk),
                has_cross_page_context=args.cross_page,
                has_cross_table_context=args.cross_table,
                has_ambiguous_fields=args.ambiguous,
                has_conflicting_values=args.conflicting,
                requires_visual_input=args.visual,
                input_token_estimate=args.input_tokens,
            )
        )
        print(
            json.dumps(
                {
                    "task_type": task.value,
                    "provider": decision.provider,
                    "model": decision.model_name,
                    "thinking_mode": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                    "timeout_seconds": decision.timeout_seconds,
                    "max_output_tokens": decision.max_output_tokens,
                    "allow_model_fallback": decision.allow_model_fallback,
                    "rationale_codes": decision.rationale_codes,
                },
                ensure_ascii=False,
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
