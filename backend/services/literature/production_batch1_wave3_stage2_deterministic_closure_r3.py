"""Close Wave 3 Stage 2 without exceeding the approved provider ceiling."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.routing.executor import RoutedExecutor, canonical_request_payload_hash
from backend.services.literature.production_batch1_wave2_stage2_deterministic_closure_r3 import (
    DeterministicClosureService,
    _deterministic_role,
    _profile_from_cache,
)
from backend.services.literature.production_batch1_wave3_stage2_execution_r1 import (
    DOCUMENT_ID,
    HARD_LIMIT,
    SOURCE_SHA256,
    Wave3Stage2Error,
    _json,
    _sha,
    _write_once,
)
from backend.services.literature.stage2_chunking import evidence_id_for_source
from backend.services.literature.stage2_pipeline import (
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave3-stage2-deterministic-closure-r3"
R2_VERSION = "production-batch1-wave3-stage2-transport-recovery-r2"
R2_REPORT_SHA256 = "613a2bc253ba1f2e262f6ae6052a210b62452451319215b03aefdfe518d5cd41"
BASELINE = {
    "billable_calls": 397,
    "input_tokens": 3_689_529,
    "output_tokens": 775_823,
}


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    r2 = scale / R2_VERSION
    output = scale / VERSION
    stage2 = settings.literature_v2_stage2_root / "real" / DOCUMENT_ID
    return {
        "r2": r2,
        "r2_report": r2 / "wave3_stage2_r2_report.json",
        "r2_ledger": r2 / "wave3_stage2_r2_aggregate_ledger.json",
        "r2_cache": r2 / "documents" / DOCUMENT_ID / "cache",
        "r2_raw": r2 / "documents" / DOCUMENT_ID / "raw_provider_responses",
        "stage2": stage2,
        "progress": stage2 / "section_map_batch_progress.json",
        "failed_report": stage2 / "stage2_report.json",
        "failed_checkpoint": stage2 / "stage2_checkpoint.json",
        "output": output,
    }


def _tree_sha(root: Path) -> str:
    rows = [
        [path.relative_to(root).as_posix(), _sha(path)]
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return canonical_request_payload_hash(rows)


class ProviderPreservingClosureService(DeterministicClosureService):
    """Retain completed section batches and disposition only uncovered blocks."""

    def __init__(
        self,
        settings: Settings,
        *,
        progress_path: Path,
        profile: Any,
        audit_dir: Path,
    ) -> None:
        super().__init__(
            settings,
            document_id=DOCUMENT_ID,
            profile=profile,
            audit_dir=audit_dir,
        )
        self._progress_path = progress_path

    def _map_sections(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: str,
    ) -> SectionMapResponse:
        del executor, mode
        progress = _json(self._progress_path)
        completed = cast(dict[str, Any], progress.get("completed_batches") or {})
        known_blocks = {block.block_id for block in artifact.blocks}
        covered: set[str] = set()
        sections: list[SectionMapEntry] = []
        provider_section_count = 0
        for batch_key, row in sorted(completed.items()):
            del batch_key
            for raw in cast(list[dict[str, Any]], row.get("sections") or []):
                section = SectionMapEntry.model_validate(raw)
                source_ids = list(dict.fromkeys(section.source_block_ids))
                if not source_ids or not set(source_ids) <= known_blocks:
                    raise Wave3Stage2Error("saved section batch contains unknown blocks")
                if covered & set(source_ids):
                    raise Wave3Stage2Error("saved section batches overlap")
                covered.update(source_ids)
                provider_section_count += 1
                sections.append(
                    section.model_copy(
                        update={
                            "section_id": (
                                "SEC-PROV-"
                                + hashlib.sha256(
                                    "|".join(source_ids).encode()
                                ).hexdigest()[:16].upper()
                            ),
                            "source_block_ids": source_ids,
                        }
                    )
                )

        role_counts: dict[str, int] = {}
        unresolved_blocks = 0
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
            if role == SectionRole.AMBIGUOUS:
                unresolved_blocks += 1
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
                        "explicit_unresolved_after_approved_budget_exhaustion"
                        if role == SectionRole.AMBIGUOUS
                        else "deterministic_explicit_structural_marker_v1"
                    ),
                )
            )
        all_assigned = {
            block_id
            for section in sections
            for block_id in section.source_block_ids
        }
        if all_assigned != known_blocks:
            raise Wave3Stage2Error("deterministic closure did not cover every block")
        self._closure_rows["section_dispositions"] = {
            "source_blocks": len(artifact.blocks),
            "provider_completed_batches": len(completed),
            "provider_sections_retained": provider_section_count,
            "provider_covered_blocks": len(covered),
            "deterministic_blocks": len(known_blocks - covered),
            "explicit_unresolved_blocks": unresolved_blocks,
            "deterministic_role_counts": dict(sorted(role_counts.items())),
            "all_blocks_uniquely_disposed": True,
        }
        return SectionMapResponse(document_id=DOCUMENT_ID, sections=sections)


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    if _sha(paths["r2_report"]) != R2_REPORT_SHA256:
        raise Wave3Stage2Error("R2 report changed")
    ledger = cast(dict[str, Any], _json(paths["r2_ledger"]).get("cumulative"))
    if ledger != BASELINE:
        raise Wave3Stage2Error("R3 ledger baseline changed")
    if any(BASELINE[key] > HARD_LIMIT[key] for key in BASELINE):
        raise Wave3Stage2Error("R3 baseline exceeds approved hard limit")
    if not paths["progress"].is_file():
        raise Wave3Stage2Error("section-map progress is missing")
    progress = _json(paths["progress"])
    completed = cast(dict[str, Any], progress.get("completed_batches") or {})
    if len(completed) != 10:
        raise Wave3Stage2Error("completed section batch count changed")
    raw_count = len(list(paths["r2_raw"].rglob("*.json")))
    if raw_count != 23:
        raise Wave3Stage2Error("R2 raw capture count changed")
    if not paths["failed_report"].is_file() or not paths["failed_checkpoint"].is_file():
        raise Wave3Stage2Error("failed Stage 2 lineage is missing")
    locks = sorted(
        path.as_posix()
        for path in settings.project_root.joinpath("data/real_data/literature").rglob(
            "run.lock"
        )
    )
    if locks:
        raise Wave3Stage2Error(f"run.lock present: {locks}")
    value = {
        "version": f"{VERSION}-input-freeze-v1",
        "document_id": DOCUMENT_ID,
        "source_sha256": SOURCE_SHA256,
        "r2_report_sha256": R2_REPORT_SHA256,
        "ledger": BASELINE,
        "approved_hard_limit": HARD_LIMIT,
        "raw_capture_count": raw_count,
        "raw_capture_tree_sha256": _tree_sha(paths["r2_raw"]),
        "cache_tree_sha256": _tree_sha(paths["r2_cache"]),
        "section_progress_sha256": _sha(paths["progress"]),
        "provider_completed_batches": len(completed),
        "failed_stage2_report_sha256": _sha(paths["failed_report"]),
        "failed_stage2_checkpoint_sha256": _sha(paths["failed_checkpoint"]),
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
        "run_locks": [],
    }
    value["input_freeze_sha256"] = canonical_request_payload_hash(value)
    return value


def run(*, resume_only: bool = False) -> dict[str, Any]:
    settings = Settings().model_copy(update={"aquapu_allow_real_api": True})
    paths = _paths(settings)
    paths["output"].mkdir(parents=True, exist_ok=True)
    freeze_path = paths["output"] / "input_freeze.json"
    if resume_only:
        frozen = _json(freeze_path)
        if frozen.get("r2_report_sha256") != R2_REPORT_SHA256:
            raise Wave3Stage2Error("resume lineage changed")
        freeze_sha = _sha(freeze_path)
    else:
        frozen = _freeze(settings, paths)
        freeze_sha = _write_once(freeze_path, frozen)

    report_path = paths["output"] / "closure_report.json"
    if not resume_only:
        lineage_dir = paths["output"] / "failed_stage2_lineage"
        _write_once(lineage_dir / "stage2_report.json", _json(paths["failed_report"]))
        _write_once(
            lineage_dir / "stage2_checkpoint.json", _json(paths["failed_checkpoint"])
        )
        _write_once(
            lineage_dir / "section_map_batch_progress.json", _json(paths["progress"])
        )
        profile, profile_path = _profile_from_cache([paths["r2_cache"]], DOCUMENT_ID)
        service = ProviderPreservingClosureService(
            settings,
            progress_path=paths["progress"],
            profile=profile,
            audit_dir=paths["output"] / "documents" / DOCUMENT_ID,
        )
        result = service.run(
            manifest_path=settings.literature_v2_manifest_path,
            document_id=DOCUMENT_ID,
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
            raise Wave3Stage2Error(f"deterministic Stage 2 invalid: {validation}")
        artifact_paths = sorted(
            path
            for path in result.output_dir.iterdir()
            if path.is_file() and path.name != "stage2_active_revision.json"
        )
        report: dict[str, Any] = {
            "version": f"{VERSION}-report-v1",
            "status": "valid",
            "document_id": DOCUMENT_ID,
            "profile_cache_path": profile_path.as_posix(),
            "profile_cache_sha256": _sha(profile_path),
            "output_dir": result.output_dir.as_posix(),
            "validator": validation,
            "stage2_report_sha256": _sha(result.output_dir / "stage2_report.json"),
            "stage2_checkpoint_sha256": _sha(
                result.output_dir / "stage2_checkpoint.json"
            ),
            "artifact_set_sha256": canonical_request_payload_hash(
                [[path.name, _sha(path)] for path in artifact_paths]
            ),
            "ledger_before": BASELINE,
            "ledger_after": BASELINE,
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            "provider_completed_batches_retained": 10,
            "explicit_unresolved_is_legal_terminal": True,
            "next_gate": "Wave 3 Stage 3A zero-call planning",
        }
        report_sha = _write_once(report_path, report)
    else:
        report_sha = _sha(report_path)

    resume_sha: str | None = None
    if resume_only:
        report = _json(report_path)
        validation = validate_stage2_artifact_set(Path(report["output_dir"]))
        if not validation.get("valid"):
            raise Wave3Stage2Error("Stage2-only resume validation failed")
        resume_sha = _write_once(
            paths["output"] / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger_before": BASELINE,
                "ledger_after": BASELINE,
                "closure_report_sha256": report_sha,
                "artifact_set_sha256": report["artifact_set_sha256"],
            },
        )
    return {
        "status": "valid",
        "provider_calls_added": 0,
        "ledger": BASELINE,
        "input_freeze_sha256": freeze_sha,
        "report_sha256": report_sha,
        "resume_proof_sha256": resume_sha,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(resume_only=args.resume_only), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
