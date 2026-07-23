"""Corpus inventory, one-document parsing, and isolated V2 artifact writing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_v2 import (
    CorpusInventorySummary,
    CorpusManifestEntry,
    ParsedDocumentArtifact,
    ParseOptions,
)
from backend.services.literature.artifacts import (
    write_json,
    write_v2_parsed_artifact,
)
from backend.services.literature.corpus_manifest import (
    discover_corpus_entries,
    load_literature_v2_config,
    read_manifest,
    validate_manifest,
    write_manifest,
)
from backend.services.literature.parsers import parser_for_source
from backend.services.literature.parsers.base import source_document_from_entry


@dataclass(frozen=True)
class InventoryResult:
    summary: CorpusInventorySummary
    proposed_manifest_path: Path
    diff_report_path: Path
    validation_valid: bool
    validation_issues: list[dict[str, Any]]

    def json_payload(self, project_root: Path) -> dict[str, Any]:
        return {
            "summary": self.summary.model_dump(mode="json"),
            "validation_valid": self.validation_valid,
            "validation_issues": self.validation_issues,
            "proposed_manifest_path": _display_path(
                self.proposed_manifest_path,
                project_root,
            ),
            "diff_report_path": _display_path(self.diff_report_path, project_root),
        }


@dataclass(frozen=True)
class ParseOneResult:
    artifact: ParsedDocumentArtifact
    mode: str
    output_path: Path

    def json_payload(self, project_root: Path) -> dict[str, Any]:
        return {
            "document_id": self.artifact.source_document.document_id,
            "mode": self.mode,
            "status": self.artifact.summary.status.value,
            "page_count": self.artifact.summary.page_count,
            "block_count": self.artifact.summary.block_count,
            "table_count": self.artifact.summary.table_count,
            "ocr_required_page_count": (self.artifact.summary.ocr_required_page_count),
            "provider_calls": 0,
            "database_writes": 0,
            "output_path": _display_path(self.output_path, project_root),
        }


def inventory_corpus(
    *,
    settings: Settings,
    manifest_path: Path,
    dry_run: bool = True,
) -> InventoryResult:
    config = load_literature_v2_config(settings.literature_v2_config)
    report, existing_entries = validate_manifest(
        manifest_path=manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if manifest_path.is_file() and not existing_entries:
        try:
            existing_entries = read_manifest(manifest_path)
        except (OSError, ValueError):
            existing_entries = []
    proposed_entries, duplicates = discover_corpus_entries(
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        existing_entries=existing_entries,
    )
    output_root = (
        settings.literature_v2_dry_run_reports_root
        if dry_run
        else settings.literature_v2_reports_root
    ) / "corpus_summary"
    proposed_path = output_root / "proposed_manifest.csv"
    diff_path = output_root / "manifest_diff.json"
    write_manifest(proposed_path, proposed_entries)
    diff = _manifest_diff(existing_entries, proposed_entries)
    diff["duplicate_files"] = duplicates
    diff["source_manifest_modified"] = False
    write_json(diff_path, diff)
    summary = _inventory_summary(
        settings=settings,
        manifest_path=manifest_path,
        existing_entries=existing_entries,
        proposed_entries=proposed_entries,
        duplicates=duplicates,
        validation_valid=report.valid,
        invalid_entry_count=len(
            {issue.document_id for issue in report.issues if issue.document_id is not None}
        ),
    )
    return InventoryResult(
        summary=summary,
        proposed_manifest_path=proposed_path,
        diff_report_path=diff_path,
        validation_valid=report.valid,
        validation_issues=[issue.model_dump(mode="json") for issue in report.issues],
    )


def parse_one(
    *,
    settings: Settings,
    manifest_path: Path,
    document_id: str,
    mode: str,
) -> ParseOneResult:
    if mode == "real":
        raise ValueError("Literature V2 Phase 1A refuses real mode.")
    if mode not in {"dry-run", "mock-local"}:
        raise ValueError("parse-one mode must be dry-run or mock-local.")
    config = load_literature_v2_config(settings.literature_v2_config)
    if document_id in config.gold_compatibility.excluded_document_ids:
        raise ValueError(f"Gold compatibility document {document_id} is excluded from V2.")
    report, entries = validate_manifest(
        manifest_path=manifest_path,
        corpus_root=settings.literature_v2_corpus_root,
        config=config,
        project_root=settings.project_root,
    )
    if not report.valid:
        messages = "; ".join(issue.message for issue in report.issues[:5])
        raise ValueError(f"Manifest validation failed: {messages}")
    matches = [entry for entry in entries if entry.document_id == document_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one manifest row for {document_id}; found {len(matches)}.")
    entry = matches[0]
    source = source_document_from_entry(entry)
    parser = parser_for_source(
        source,
        corpus_root=settings.literature_v2_corpus_root,
        quality_config=config.page_quality,
    )
    artifact = parser.parse(
        source,
        options=ParseOptions(
            enable_ocr=False,
            preserve_native_text=config.ocr.preserve_native_text,
            preserve_ocr_text=config.ocr.preserve_ocr_text,
        ),
    )
    if mode == "mock-local":
        output_path = write_v2_parsed_artifact(
            artifact,
            parsed_root=settings.literature_v2_parsed_root,
        )
    else:
        output_path = (
            settings.literature_v2_dry_run_reports_root
            / "parsing_quality"
            / document_id
            / "parse_dry_run.json"
        )
        write_json(
            output_path,
            {
                "source_document": artifact.source_document.model_dump(mode="json"),
                "summary": artifact.summary.model_dump(mode="json"),
                "page_quality": [
                    {
                        "page_index": page.page_index,
                        "parse_status": page.parse_status.value,
                        "quality_metrics": page.quality_metrics.model_dump(mode="json"),
                        "quality_issues": [
                            issue.model_dump(mode="json") for issue in page.quality_issues
                        ],
                        "ocr_decision": page.ocr_decision.model_dump(mode="json"),
                    }
                    for page in artifact.pages
                ],
                "warnings": artifact.warnings,
                "errors": artifact.errors,
                "provider_calls": 0,
                "database_writes": 0,
            },
        )
    return ParseOneResult(artifact=artifact, mode=mode, output_path=output_path)


def write_parsed_artifact(
    artifact: ParsedDocumentArtifact,
    *,
    parsed_root: Path,
) -> Path:
    """Compatibility wrapper for the canonical literature artifact writer."""

    return write_v2_parsed_artifact(artifact, parsed_root=parsed_root)


def _inventory_summary(
    *,
    settings: Settings,
    manifest_path: Path,
    existing_entries: list[CorpusManifestEntry],
    proposed_entries: list[CorpusManifestEntry],
    duplicates: dict[str, list[str]],
    validation_valid: bool,
    invalid_entry_count: int,
) -> CorpusInventorySummary:
    by_type: dict[str, int] = {}
    by_language: dict[str, int] = {}
    for entry in proposed_entries:
        by_type[entry.document_type.value] = by_type.get(entry.document_type.value, 0) + 1
        by_language[entry.language.value] = by_language.get(entry.language.value, 0) + 1
    return CorpusInventorySummary(
        corpus_name=load_literature_v2_config(settings.literature_v2_config).default_corpus_name,
        corpus_root=_display_path(
            settings.literature_v2_corpus_root,
            settings.project_root,
        ),
        manifest_path=_display_path(manifest_path, settings.project_root),
        total_entries=len(existing_entries),
        valid_entries=len(existing_entries) if validation_valid else 0,
        duplicate_entries=sum(len(paths) for paths in duplicates.values()),
        excluded_gold_entries=sum(
            entry.status.value == "excluded_gold" for entry in proposed_entries
        ),
        invalid_entries=invalid_entry_count,
        proposed_entries=len(proposed_entries),
        by_document_type=by_type,
        by_language=by_language,
        warnings=(
            []
            if manifest_path.is_file()
            else [
                "Formal manifest is unavailable; generated a proposal only.",
            ]
        ),
    )


def _manifest_diff(
    existing: list[CorpusManifestEntry],
    proposed: list[CorpusManifestEntry],
) -> dict[str, Any]:
    existing_by_hash = {entry.sha256.casefold(): entry for entry in existing}
    proposed_by_hash = {entry.sha256.casefold(): entry for entry in proposed}
    added = [
        proposed_by_hash[digest].model_dump(mode="json")
        for digest in sorted(set(proposed_by_hash) - set(existing_by_hash))
    ]
    removed = [
        existing_by_hash[digest].model_dump(mode="json")
        for digest in sorted(set(existing_by_hash) - set(proposed_by_hash))
    ]
    changed = []
    for digest in sorted(set(existing_by_hash) & set(proposed_by_hash)):
        before = existing_by_hash[digest]
        after = proposed_by_hash[digest]
        if before.model_dump() != after.model_dump():
            changed.append(
                {
                    "sha256": digest,
                    "before": before.model_dump(mode="json"),
                    "after": after.model_dump(mode="json"),
                }
            )
    return {"added": added, "removed": removed, "changed": changed}


def _display_path(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    root = project_root.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else path.name
