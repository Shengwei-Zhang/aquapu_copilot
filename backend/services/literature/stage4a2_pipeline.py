"""Stage 4A.2 orchestration: candidate repair + post-review reconciliation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from backend.core.config import Settings
from backend.domain.literature_stage4a2 import Stage4A2Report
from backend.services.literature.stage4a2_candidate_repair import (
    repair_stage3a_candidate_ids,
)
from backend.services.literature.stage4a2_reconcile import run_reconciliation


class Stage4A2BlockedError(RuntimeError):
    """Raised when Stage 4A.2 reconciliation cannot complete safely."""


class Stage4A2PipelineService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def output_dir(self, document_id: str, mode: str) -> Path:
        return self.settings.literature_v2_stage4a2_root / mode / document_id

    def reconcile(
        self,
        *,
        document_id: str,
        mode: Literal["mock-local", "real"] = "real",
        repair_stage3a: bool = True,
    ) -> Stage4A2Report:
        stage3a_dir = (
            self.settings.literature_v2_stage3a_root / mode / document_id
        )
        stage3c_dir = (
            self.settings.literature_v2_stage3c_root / mode / document_id
        )
        import_dir = self.settings.literature_v2_stage4a_root / mode / document_id
        out_dir = self.output_dir(document_id, mode)
        out_dir.mkdir(parents=True, exist_ok=True)

        required = [
            stage3c_dir / "normalized_document_package.json",
            import_dir / "reviewed_document_package.json",
            import_dir / "review_decisions.jsonl",
            import_dir / "review_missing_facts.jsonl",
            import_dir / "review_report.json",
        ]
        missing = [path.as_posix() for path in required if not path.is_file()]
        if missing:
            raise Stage4A2BlockedError(f"missing immutable inputs: {missing}")

        stage3c_hash_before = (
            __import__("hashlib")
            .sha256((stage3c_dir / "normalized_document_package.json").read_bytes())
            .hexdigest()
        )

        repair_meta: dict[str, Any] | None = None
        if repair_stage3a and (stage3a_dir / "stage3a_report.json").is_file():
            repair_meta = repair_stage3a_candidate_ids(
                stage3a_dir=stage3a_dir,
                lineage_dir=out_dir / "lineage",
                audit_out=out_dir / "candidate_duplicate_audit.json",
                migration_out=out_dir / "candidate_id_migration.jsonl",
            )

        report = run_reconciliation(
            document_id=document_id,
            stage3c_dir=stage3c_dir,
            import_dir=import_dir,
            output_dir=out_dir,
            stage3c_hash_before=stage3c_hash_before,
            candidate_repair_meta=repair_meta,
        )
        if not report.stage3c_unchanged:
            raise Stage4A2BlockedError("Stage 3C package hash changed during reconcile")
        return report
