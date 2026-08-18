"""Dry-run validation through the production DeepSeek router."""

import csv
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.llm.routing import create_deepseek_router
from backend.llm.routing.models import RiskLevel, TaskContext
from backend.llm.routing.task_types import TaskType


class RouteValidationService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.router = create_deepseek_router(self.settings)

    def validate(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for context in self._contexts():
            decision = self.router.route(context)
            rows.append(
                {
                    "task_type": context.task_type.value,
                    "document_id": context.document_id,
                    "provider": decision.provider,
                    "model_name": decision.model_name,
                    "thinking_mode": decision.thinking_mode.value,
                    "reasoning_effort": decision.reasoning_effort,
                    "routing_policy_version": (
                        decision.routing_policy_version
                    ),
                    "model_context_window": decision.model_context_window,
                    "effective_input_limit": decision.effective_input_limit,
                    "soft_input_target_tokens": (
                        decision.soft_input_target_tokens
                    ),
                    "route_reason_codes": ",".join(
                        decision.route_reason_codes
                    ),
                    "complexity_score": decision.complexity_score,
                    "escalated_from": decision.escalated_from,
                    "escalation_reason": decision.escalation_reason,
                    "api_called": False,
                    "fallback_enabled": decision.allow_model_fallback,
                }
            )
        return rows

    def export(self) -> tuple[Path, Path]:
        rows = self.validate()
        csv_path = self.settings.evaluation_path(
            f"{self.settings.deepseek_route_validation_stem}.csv"
        )
        md_path = self.settings.evaluation_path(
            f"{self.settings.deepseek_route_validation_stem}.md"
        )
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=list(rows[0]),
                lineterminator="\n",
            )
            writer.writeheader()
            writer.writerows(rows)
        lines = [
            "# DeepSeek Route Validation v1.3",
            "",
            "- Mode: dry-run",
            "- Real API calls: 0",
            "- Decisions below come from the production DeepSeekRouter.",
            "",
        ]
        lines.extend(
            (
                f"- {row['task_type']}: `{row['provider']}` / "
                f"`{row['model_name']}` / `{row['reasoning_effort']}`"
            )
            for row in rows
        )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return csv_path, md_path

    def _contexts(self) -> list[TaskContext]:
        first, second = self.settings.pilot_document_ids
        return [
            TaskContext(
                task_type=TaskType.DETERMINISTIC_VALIDATION,
                document_id=first,
            ),
            TaskContext(
                task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                document_id=first,
            ),
            TaskContext(
                task_type=TaskType.TABLE_SEMANTIC_CLASSIFICATION,
                document_id=first,
                has_ambiguous_fields=True,
            ),
            TaskContext(
                task_type=TaskType.LITERATURE_DOCUMENT_PROFILE,
                document_id=first,
            ),
            TaskContext(
                task_type=TaskType.LITERATURE_SECTION_MAP,
                document_id=first,
            ),
            TaskContext(
                task_type=TaskType.LITERATURE_CHUNK_CLASSIFICATION,
                document_id=first,
            ),
            TaskContext(
                task_type=(
                    TaskType.LITERATURE_CHUNK_CLASSIFICATION_AMBIGUOUS
                ),
                document_id=first,
                has_ambiguous_fields=True,
            ),
            TaskContext(
                task_type=TaskType.MATERIAL_ROLE_CLASSIFICATION,
                document_id=second,
            ),
            TaskContext(
                task_type=TaskType.EXPERIMENT_SERIES_DEFINITION,
                document_id=first,
                risk_level=RiskLevel.HIGH,
                has_cross_table_context=True,
            ),
            TaskContext(
                task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
                document_id=second,
                metadata={"branch_count": 2},
            ),
            TaskContext(
                task_type=TaskType.PROCEDURE_BRANCH_RECONSTRUCTION,
                document_id=second,
                has_cross_page_context=True,
                has_conflicting_values=True,
                metadata={"branch_count": 3},
            ),
            TaskContext(
                task_type=TaskType.FINAL_MACHINE_AUDIT,
                document_id=first,
                risk_level=RiskLevel.CRITICAL,
            ),
        ]
