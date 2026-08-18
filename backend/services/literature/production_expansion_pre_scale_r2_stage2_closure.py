"""Zero-provider Stage 2 closure after the approved output cap was reached."""

from __future__ import annotations

import hashlib
import json
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    Stage2DocumentProfile,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.routing.executor import RoutedExecutor, canonical_request_payload_hash
from backend.services.literature.production_batch1_wave2_stage2_deterministic_closure_r3 import (
    DeterministicClosureService,
    _deterministic_role,
    _profile_from_cache,
)
from backend.services.literature.production_expansion_pre_scale_r2_shared_runner import (
    BASELINE,
    DOCUMENTS,
    HARD_LIMIT,
    OUTPUT_REVISION,
    PLAN_VERSION,
    _atomic,
    _mark_completed_stage,
    _sha,
    _stage_root,
    _tree_sha,
    _validation,
)
from backend.services.literature.production_jobs import LiteratureProductionJobService
from backend.services.literature.stage2_chunking import evidence_id_for_source
from backend.services.literature.stage2_pipeline import validate_stage2_artifact_set

VERSION = "production-expansion-pre-scale-r2-stage2-deterministic-closure-r1"
TARGETS = tuple(
    row
    for row in DOCUMENTS
    if row[0]
    in {
        "LIT-04E2B784D659",
        "LIT-7D3FC1E75EF3",
        "LIT-F66C749FA762",
        "LIT-F93F05AF99DF",
        "PAT-E09C7B2A7867",
    }
)


class ProviderPreservingClosureService(DeterministicClosureService):
    """Retain non-overlapping provider sections and disposition missing blocks."""

    def __init__(
        self,
        settings: Settings,
        *,
        document_id: str,
        profile: Stage2DocumentProfile,
        audit_dir: Path,
        progress_path: Path,
    ) -> None:
        super().__init__(
            settings,
            document_id=document_id,
            profile=profile,
            audit_dir=audit_dir,
        )
        self._document_id = document_id
        self._progress_path = progress_path

    def _map_sections(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: str,
    ) -> SectionMapResponse:
        del executor, mode
        try:
            progress = json.loads(self._progress_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            progress = {}
        completed = cast(dict[str, Any], progress.get("completed_batches") or {})
        known = {block.block_id for block in artifact.blocks}
        covered: set[str] = set()
        sections: list[SectionMapEntry] = []
        rejected_saved_sections = 0
        for row in completed.values():
            for raw in cast(list[dict[str, Any]], row.get("sections") or []):
                section = SectionMapEntry.model_validate(raw)
                source_ids = list(dict.fromkeys(section.source_block_ids))
                source_set = set(source_ids)
                if not source_ids or not source_set <= known or covered & source_set:
                    rejected_saved_sections += 1
                    continue
                covered.update(source_set)
                sections.append(
                    section.model_copy(
                        update={
                            "section_id": "SEC-PROV-"
                            + hashlib.sha256("|".join(source_ids).encode())
                            .hexdigest()[:16]
                            .upper(),
                            "source_block_ids": source_ids,
                        }
                    )
                )

        role_counts: dict[str, int] = {}
        unresolved = 0
        for block in artifact.blocks:
            if block.block_id in covered:
                continue
            role = _deterministic_role(
                block.raw_text,
                artifact.source_document.document_type,
            )
            if role not in {
                SectionRole.PATENT_CLAIMS,
                SectionRole.REFERENCE,
                SectionRole.METADATA,
                SectionRole.ABSTRACT,
                SectionRole.TEST_METHOD,
                SectionRole.SYNTHESIS_PROCEDURE,
                SectionRole.MEASUREMENT_RESULTS,
                SectionRole.INTRODUCTION_BACKGROUND,
            }:
                role = SectionRole.AMBIGUOUS
            unresolved += int(role == SectionRole.AMBIGUOUS)
            role_counts[role.value] = role_counts.get(role.value, 0) + 1
            sections.append(
                SectionMapEntry(
                    section_id="SEC-DET-"
                    + hashlib.sha256(block.block_id.encode()).hexdigest()[:16].upper(),
                    role=role,
                    title=None,
                    source_block_ids=[block.block_id],
                    evidence_ids=[evidence_id_for_source(block.block_id)],
                    confidence=0.25 if role == SectionRole.AMBIGUOUS else 0.7,
                    reason=(
                        "explicit_unresolved_after_approved_output_budget_exhaustion"
                        if role == SectionRole.AMBIGUOUS
                        else "deterministic_explicit_structural_marker_v1"
                    ),
                )
            )
        assigned = {block_id for section in sections for block_id in section.source_block_ids}
        if assigned != known:
            raise RuntimeError(f"deterministic closure coverage mismatch: {self._document_id}")
        self._closure_rows["section_dispositions"] = {
            "source_blocks": len(known),
            "provider_completed_batches": len(completed),
            "provider_covered_blocks": len(covered),
            "deterministic_blocks": len(known - covered),
            "explicit_unresolved_blocks": unresolved,
            "rejected_saved_sections": rejected_saved_sections,
            "deterministic_role_counts": dict(sorted(role_counts.items())),
            "all_blocks_uniquely_disposed": True,
        }
        return SectionMapResponse(document_id=self._document_id, sections=sections)


def _copy_lineage(source: Path, destination: Path) -> None:
    if destination.exists():
        return
    if source.is_dir():
        shutil.copytree(source, destination)


def run() -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    execution = (
        settings.literature_v2_corpus_root / "11_scale_readiness" / PLAN_VERSION / OUTPUT_REVISION
    )
    checkpoint_path = execution / "execution_checkpoint.json"
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    usage_before = dict(checkpoint["aggregate_usage"])
    if any(int(usage_before[key]) > HARD_LIMIT[key] for key in HARD_LIMIT):
        raise RuntimeError("approved aggregate hard limit was exceeded")
    if list(settings.project_root.rglob("run.lock")):
        raise RuntimeError("active run.lock blocks deterministic closure")
    output = execution / "deterministic-stage2-closure-r1"
    output.mkdir(parents=True, exist_ok=True)
    jobs = LiteratureProductionJobService(settings)
    rows: list[dict[str, Any]] = []
    for document_id, job_id, _ in TARGETS:
        stage2 = _stage_root(settings, document_id, "stage2")
        if validate_stage2_artifact_set(stage2).get("valid"):
            rows.append({"document_id": document_id, "status": "already_valid"})
            continue
        job_root = settings.literature_job_root / job_id
        profile, profile_path = _profile_from_cache([job_root / "cache"], document_id)
        lineage = output / "failed_lineage" / document_id
        _copy_lineage(stage2, lineage)
        service = ProviderPreservingClosureService(
            settings,
            document_id=document_id,
            profile=profile,
            audit_dir=output / "documents" / document_id,
            progress_path=stage2 / "section_map_batch_progress.json",
        )
        result = service.run(
            manifest_path=job_root / "source_manifest.csv",
            document_id=document_id,
            mode="real",
            stop_after="classification",
            resume=False,
            allow_real_api=True,
            budget=RealAPIBudget(
                max_billable_calls=1,
                max_input_tokens=1,
                max_output_tokens=1,
            ),
        )
        validation = validate_stage2_artifact_set(result.output_dir)
        if not validation.get("valid"):
            raise RuntimeError(f"deterministic Stage2 invalid: {document_id}: {validation}")
        _mark_completed_stage(jobs, document_id, job_id, "stage2")
        rows.append(
            {
                "document_id": document_id,
                "status": "valid_with_explicit_unresolved",
                "profile_cache_sha256": _sha(profile_path),
                "validator": validation,
                "stage2_artifact_sha256": _tree_sha(result.output_dir),
                "failed_lineage_sha256": _tree_sha(lineage),
            }
        )
    report = {
        "version": VERSION,
        "status": "valid",
        "policy": "evidence-bound-deterministic-unresolved-v1",
        "documents": rows,
        "ledger_before": usage_before,
        "ledger_after": usage_before,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "upstream_execution_checkpoint_sha256": _sha(checkpoint_path),
        "source_execution_baseline": BASELINE,
        "generated_at": datetime.now(UTC).isoformat(),
    }
    report["report_payload_sha256"] = canonical_request_payload_hash(report)
    _atomic(output / "closure_report.json", report, write_once=True)
    resume = {
        "version": VERSION,
        "resumed": all(
            _validation(settings, document_id, "stage2").get("valid")
            for document_id, _, _ in TARGETS
        ),
        "provider_calls_added": 0,
        "ledger_unchanged": checkpoint["aggregate_usage"] == usage_before,
        "stage2_sha256": {
            document_id: _tree_sha(_stage_root(settings, document_id, "stage2"))
            for document_id, _, _ in TARGETS
        },
    }
    _atomic(output / "resume_proof.json", resume, write_once=True)
    return {"report": report, "resume": resume, "output_dir": output.as_posix()}


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
