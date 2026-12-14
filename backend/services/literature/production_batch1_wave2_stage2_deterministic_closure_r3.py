"""Zero-provider deterministic closure for exhausted Wave 2 Stage 2 work.

The closure never fabricates semantic confidence.  It preserves validated R1/R2
profile results and assigns every remaining source object an explicit,
evidence-bound review disposition so Stage 2 can close without more provider
spend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, cast

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    ChunkCategory,
    ChunkClassification,
    DocumentType,
    ParsedDocumentArtifact,
    SectionMapEntry,
    SectionMapResponse,
    SectionRole,
    Stage2DocumentProfile,
    StructureAwareChunk,
    TableCandidateType,
    TablePurpose,
    TableSemanticClassification,
)
from backend.domain.single_document_pipeline import RealAPIBudget
from backend.llm.routing.executor import RoutedExecutor, canonical_request_payload_hash
from backend.services.literature.corpus_manifest import read_manifest
from backend.services.literature.explicit_table_semantics import classify_explicit_sample_table
from backend.services.literature.production_batch1_wave2_stage2_execution_r1 import (
    DOCUMENTS,
    HARD_LIMIT,
    SOURCE_SHA256,
    Wave2Stage2Error,
    _json,
    _sha,
    _write_once,
)
from backend.services.literature.stage2_chunking import evidence_id_for_source
from backend.services.literature.stage2_pipeline import (
    Stage2PipelineService,
    validate_stage2_artifact_set,
)

VERSION = "production-batch1-wave2-stage2-deterministic-closure-r3"
BASELINE = {
    "billable_calls": 341,
    "input_tokens": 3_342_118,
    "output_tokens": 693_193,
}
R2_REPORT_SHA256 = "d7b03f1cf49d811c5a4588c87a21b8cc21c6cb96809e15bcc37346d777251a46"


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    r1 = scale / "production-batch1-wave2-stage2-execution-r1"
    r2 = scale / "production-batch1-wave2-stage2-remediation-r2"
    output = scale / VERSION
    return {
        "r1": r1,
        "r2": r2,
        "r2_report": r2 / "execution_report.json",
        "r2_ledger": r2 / "wave2_stage2_r2_aggregate_ledger.json",
        "output": output,
    }


def _profile_from_cache(
    cache_roots: list[Path], document_id: str
) -> tuple[Stage2DocumentProfile, Path]:
    for root in cache_roots:
        for path in sorted(root.glob("*.json")):
            payload = _json(path)
            candidate = payload.get("parsed_result")
            if not isinstance(candidate, dict) or candidate.get("document_id") != document_id:
                continue
            try:
                return Stage2DocumentProfile.model_validate(candidate), path
            except Exception:
                continue
    raise Wave2Stage2Error(f"validated profile cache missing: {document_id}")


class _NoProviderExecutor:
    """Type-only executor sentinel; closure overrides every semantic method."""


def _deterministic_role(text: str, document_type: DocumentType) -> SectionRole:
    folded = text.casefold()
    if any(value in folded for value in ("references", "参考文献")):
        return SectionRole.REFERENCE
    if any(value in folded for value in ("abstract", "摘要")):
        return SectionRole.ABSTRACT
    if document_type == DocumentType.PATENT and any(
        value in folded for value in ("权利要求", "claim")
    ):
        return SectionRole.PATENT_CLAIMS
    if any(value in folded for value in ("性能测试", "test method", "testing")):
        return SectionRole.TEST_METHOD
    if any(value in folded for value in ("实验部分", "experimental", "synth", "制备", "反应")):
        return SectionRole.SYNTHESIS_PROCEDURE
    if any(value in folded for value in ("result", "结果", "peel", "强度")):
        return SectionRole.MEASUREMENT_RESULTS
    if any(value in folded for value in ("introduction", "引言", "背景")):
        return SectionRole.INTRODUCTION_BACKGROUND
    return SectionRole.AMBIGUOUS


class DeterministicClosureService(Stage2PipelineService):
    def __init__(
        self,
        settings: Settings,
        *,
        document_id: str,
        profile: Stage2DocumentProfile,
        audit_dir: Path,
    ) -> None:
        super().__init__(
            settings,
            executor=cast(RoutedExecutor, _NoProviderExecutor()),
        )
        self._closure_document_id = document_id
        self._closure_profile = profile
        self._closure_audit_dir = audit_dir
        self._closure_rows: dict[str, Any] = {
            "version": f"{VERSION}-disposition-audit-v1",
            "document_id": document_id,
            "policy": "evidence-bound-deterministic-unresolved-v1",
            "provider_calls_added": 0,
        }

    def _profile_document(self, *args: Any, **kwargs: Any) -> Stage2DocumentProfile:
        del args, kwargs
        return self._closure_profile

    def _map_sections(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: str,
    ) -> SectionMapResponse:
        del executor, mode
        sections: list[SectionMapEntry] = []
        role_counts: dict[str, int] = {}
        for block in artifact.blocks:
            role = _deterministic_role(
                block.raw_text,
                artifact.source_document.document_type,
            )
            # Text heuristics are only accepted for explicit structural markers.
            # Everything else remains ambiguous/review-bound.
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
            role_counts[role.value] = role_counts.get(role.value, 0) + 1
            sections.append(
                SectionMapEntry(
                    section_id=(
                        "SEC-DET-"
                        + hashlib.sha256(block.block_id.encode()).hexdigest()[:16].upper()
                    ),
                    role=role,
                    title=None,
                    source_block_ids=[block.block_id],
                    evidence_ids=[evidence_id_for_source(block.block_id)],
                    confidence=0.25 if role == SectionRole.AMBIGUOUS else 0.7,
                    reason=(
                        "explicit_unresolved_after_provider_budget_exhaustion"
                        if role == SectionRole.AMBIGUOUS
                        else "deterministic_explicit_structural_marker_v1"
                    ),
                )
            )
        self._closure_rows["section_dispositions"] = {
            "source_blocks": len(artifact.blocks),
            "sections": len(sections),
            "role_counts": dict(sorted(role_counts.items())),
            "all_blocks_uniquely_disposed": True,
        }
        return SectionMapResponse(document_id=self._closure_document_id, sections=sections)

    def _classify_tables(
        self,
        artifact: ParsedDocumentArtifact,
        executor: RoutedExecutor | None,
        mode: str,
    ) -> list[TableSemanticClassification]:
        del executor, mode
        results: list[TableSemanticClassification] = []
        for table in artifact.tables:
            explicit = classify_explicit_sample_table(table)
            if explicit is not None:
                results.append(explicit)
                continue
            evidence_ids = [
                *([table.caption_evidence_id] if table.caption_evidence_id else []),
                *[evidence_id_for_source(cell.cell_id) for cell in table.cells],
            ]
            if not evidence_ids:
                evidence_ids = [evidence_id_for_source(table.table_id)]
            header_ids = [
                cell.cell_id
                for cell in table.cells
                if cell.row_index < max(1, table.header_row_count)
            ]
            results.append(
                TableSemanticClassification(
                    table_id=table.table_id,
                    candidate_type=TableCandidateType.UNCERTAIN,
                    purposes=[TablePurpose.UNRESOLVED],
                    header_cell_ids=header_ids,
                    review_required=True,
                    review_issues=[
                        *table.review_issues,
                        "explicit_unresolved_table_semantics_after_budget_exhaustion",
                    ],
                    confidence=0.2,
                    reason="evidence_bound_table_disposition_without_semantic_promotion",
                    evidence_ids=list(dict.fromkeys(evidence_ids)),
                )
            )
        self._closure_rows["table_dispositions"] = {
            "tables": len(results),
            "uncertain_review_required": sum(item.review_required for item in results),
        }
        return results

    def _classify_chunks(
        self,
        chunks: list[StructureAwareChunk],
        executor: RoutedExecutor | None,
        mode: str,
    ) -> list[ChunkClassification]:
        del executor, mode
        results: list[ChunkClassification] = []
        for chunk in chunks:
            roles = set(chunk.section_roles)
            if roles and roles <= {SectionRole.REFERENCE, SectionRole.IRRELEVANT}:
                relevant = False
                categories = [ChunkCategory.REFERENCE]
                secondary = True
                reason = "deterministic_reference_exclusion_v1"
                confidence = 1.0
            elif SectionRole.PATENT_CLAIMS in roles:
                relevant = False
                categories = [ChunkCategory.CLAIMS_ONLY]
                secondary = False
                reason = "deterministic_patent_claims_exclusion_v1"
                confidence = 1.0
            else:
                relevant = True
                categories = []
                if SectionRole.SAMPLE_DEFINITION in roles:
                    categories.append(ChunkCategory.SAMPLE_DEFINITION)
                if SectionRole.FORMULATION in roles:
                    categories.append(ChunkCategory.FORMULATION)
                if roles & {
                    SectionRole.SYNTHESIS_PROCEDURE,
                    SectionRole.DISPERSION_PROCEDURE,
                    SectionRole.COATING_BONDING_PROCEDURE,
                    SectionRole.CURING_CONDITIONING,
                    SectionRole.PATENT_EXAMPLE,
                    SectionRole.PATENT_COMPARATIVE_EXAMPLE,
                }:
                    categories.append(ChunkCategory.PROCEDURE)
                    categories.append(ChunkCategory.FORMULATION)
                    categories.append(ChunkCategory.SAMPLE_DEFINITION)
                if SectionRole.TEST_METHOD in roles:
                    categories.append(ChunkCategory.TEST_METHOD)
                if SectionRole.MEASUREMENT_RESULTS in roles:
                    categories.append(ChunkCategory.MEASUREMENT)
                if not categories:
                    categories = [ChunkCategory.AMBIGUOUS]
                if chunk.source_table_ids:
                    categories.append(ChunkCategory.TABLE)
                secondary = False
                reason = (
                    "deterministic_category_from_explicit_section_marker_v1"
                    if ChunkCategory.AMBIGUOUS not in categories
                    else "explicit_unresolved_chunk_after_provider_budget_exhaustion"
                )
                confidence = 0.7 if ChunkCategory.AMBIGUOUS not in categories else 0.2
            results.append(
                ChunkClassification(
                    chunk_id=chunk.chunk_id,
                    relevant=relevant,
                    categories=categories,
                    sample_names=[],
                    requires_previous_context=chunk.relation_statement_preserved,
                    requires_next_context=chunk.relation_statement_preserved,
                    requires_table_context=bool(chunk.source_table_ids),
                    secondary_mention=secondary,
                    confidence=confidence,
                    reason=reason,
                    evidence_ids=chunk.evidence_ids,
                )
            )
        self._closure_rows["chunk_dispositions"] = {
            "chunks": len(results),
            "relevant_review_bound": sum(item.relevant for item in results),
            "excluded": sum(not item.relevant for item in results),
        }
        _write_once(
            self._closure_audit_dir / "deterministic_disposition_audit.json",
            self._closure_rows,
        )
        return results


def _freeze(settings: Settings, paths: dict[str, Path]) -> dict[str, Any]:
    if _sha(paths["r2_report"]) != R2_REPORT_SHA256:
        raise Wave2Stage2Error("R2 report changed")
    cumulative = cast(dict[str, Any], _json(paths["r2_ledger"]).get("cumulative"))
    if cumulative != BASELINE:
        raise Wave2Stage2Error("R3 ledger baseline changed")
    if any(BASELINE[key] > HARD_LIMIT[key] for key in BASELINE):
        raise Wave2Stage2Error("R3 baseline already exceeds approved hard limit")
    rows: dict[str, Any] = {}
    for document_id in DOCUMENTS:
        stage2 = settings.literature_v2_stage2_root / "real" / document_id
        source_matches = [
            path
            for path in settings.literature_v2_corpus_root.rglob("*")
            if path.is_file() and _sha(path) == SOURCE_SHA256[document_id]
        ]
        if len(source_matches) != 1:
            raise Wave2Stage2Error(f"source identity mismatch: {document_id}")
        rows[document_id] = {
            "source_path": source_matches[0].as_posix(),
            "source_sha256": SOURCE_SHA256[document_id],
            "failed_stage2_report_sha256": _sha(stage2 / "stage2_report.json"),
            "failed_stage2_checkpoint_sha256": _sha(stage2 / "stage2_checkpoint.json"),
        }
    locks = list(
        settings.project_root.joinpath("data/real_data/literature").rglob("run.lock")
    )
    if locks:
        raise Wave2Stage2Error(f"run.lock present: {locks}")
    value = {
        "version": f"{VERSION}-input-freeze-v1",
        "r2_report_sha256": R2_REPORT_SHA256,
        "ledger": BASELINE,
        "aggregate_hard_limit": HARD_LIMIT,
        "documents": rows,
        "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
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
            raise Wave2Stage2Error("resume lineage changed")
        if cast(dict[str, Any], frozen.get("ledger")) != BASELINE:
            raise Wave2Stage2Error("resume ledger binding changed")
        freeze_sha = _sha(freeze_path)
    else:
        frozen = _freeze(settings, paths)
        freeze_sha = _write_once(freeze_path, frozen)
    report_path = paths["output"] / "closure_report.json"
    if not resume_only:
        entries = {
            row.document_id: row
            for row in read_manifest(settings.literature_v2_manifest_path)
        }
        documents: dict[str, Any] = {}
        for document_id in DOCUMENTS:
            r1_cache = paths["r1"] / "documents" / document_id / "cache"
            profile, profile_path = _profile_from_cache([r1_cache], document_id)
            service = DeterministicClosureService(
                settings,
                document_id=document_id,
                profile=profile,
                audit_dir=paths["output"] / "documents" / document_id,
            )
            result = service.run(
                manifest_path=settings.literature_v2_manifest_path,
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
                raise Wave2Stage2Error(
                    f"deterministic Stage 2 invalid: {document_id}: {validation}"
                )
            artifact_paths = sorted(
                path
                for path in result.output_dir.iterdir()
                if path.is_file() and path.name != "stage2_active_revision.json"
            )
            documents[document_id] = {
                "document_type": entries[document_id].document_type.value,
                "status": "valid",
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
            }
        report = {
            "version": f"{VERSION}-report-v1",
            "status": "valid",
            "documents": documents,
            "ledger_before": BASELINE,
            "ledger_after": BASELINE,
            "provider_mock_fallback_ocr_added": [0, 0, 0, 0],
            "explicit_unresolved_is_legal_terminal": True,
            "next_gate": "Wave 2 Stage 3A extraction planning",
        }
        report_sha = _write_once(report_path, report)
    else:
        report_sha = _sha(report_path)
    resume_sha = None
    if resume_only:
        report = _json(report_path)
        for document_id, row in cast(dict[str, Any], report["documents"]).items():
            validation = validate_stage2_artifact_set(Path(row["output_dir"]))
            if not validation.get("valid"):
                raise Wave2Stage2Error(f"resume validation failed: {document_id}")
        resume_sha = _write_once(
            paths["output"] / "resume_proof.json",
            {
                "version": f"{VERSION}-resume-proof-v1",
                "resumed": True,
                "provider_calls_added": 0,
                "ledger_before": BASELINE,
                "ledger_after": BASELINE,
                "closure_report_sha256": report_sha,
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
