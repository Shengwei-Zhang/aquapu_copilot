"""Validated, non-overwriting corpus-manifest operations for Literature V2."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    LiteratureV2Config,
    ManifestStatus,
    ManifestValidationIssue,
    ManifestValidationReport,
    SourceFormat,
)
from backend.services.literature.parsers.base import sha256_file

MANIFEST_FIELDS = tuple(CorpusManifestEntry.model_fields)
_PREFIXES = {
    DocumentType.JOURNAL_ARTICLE: "LIT",
    DocumentType.PATENT: "PAT",
    DocumentType.MASTER_THESIS: "THS",
    DocumentType.DOCTORAL_THESIS: "THS",
    DocumentType.SUPPORTING_INFORMATION: "SI",
    DocumentType.REPORT: "REP",
    DocumentType.UNKNOWN: "UNK",
}
_GENERATED_DIRECTORIES = {"01_manifest", "02_parsed", "06_reports"}


def load_literature_v2_config(path: Path) -> LiteratureV2Config:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a YAML object.")
    return LiteratureV2Config.model_validate(payload)


def read_manifest(path: Path) -> list[CorpusManifestEntry]:
    """Read CSV rows without changing the human-maintained manifest."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None:
            raise ValueError("Manifest has no header.")
        unknown = sorted(set(reader.fieldnames) - set(MANIFEST_FIELDS))
        if unknown:
            raise ValueError(f"Unknown manifest columns: {', '.join(unknown)}")
        entries: list[CorpusManifestEntry] = []
        for row_number, row in enumerate(reader, start=2):
            payload = _row_payload(row)
            if not payload:
                continue
            try:
                entries.append(CorpusManifestEntry.model_validate(payload))
            except ValidationError as exc:
                raise ValueError(f"Manifest row {row_number} is invalid: {exc}") from exc
        return entries


def validate_manifest(
    *,
    manifest_path: Path,
    corpus_root: Path,
    config: LiteratureV2Config,
    project_root: Path,
) -> tuple[ManifestValidationReport, list[CorpusManifestEntry]]:
    """Validate schema, files, hashes, parents, duplicates, and Gold exclusion."""

    report_path = _project_relative(manifest_path, project_root)
    if not manifest_path.is_file():
        return (
            ManifestValidationReport(
                manifest_path=report_path,
                valid=False,
                issues=[
                    ManifestValidationIssue(
                        code="manifest_missing",
                        message="The corpus manifest does not exist.",
                    )
                ],
            ),
            [],
        )
    try:
        entries = read_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        return (
            ManifestValidationReport(
                manifest_path=report_path,
                valid=False,
                issues=[
                    ManifestValidationIssue(
                        code="manifest_schema_invalid",
                        message=str(exc),
                    )
                ],
            ),
            [],
        )
    issues: list[ManifestValidationIssue] = []
    document_ids = {entry.document_id for entry in entries}
    seen_ids: set[str] = set()
    hashes: dict[str, list[CorpusManifestEntry]] = defaultdict(list)
    excluded = set(config.gold_compatibility.excluded_document_ids)
    supported = {value.casefold() for value in config.supported_extensions}
    for row_number, entry in enumerate(entries, start=2):
        if entry.document_id in seen_ids:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "duplicate_document_id",
                    "document_id appears more than once.",
                )
            )
        seen_ids.add(entry.document_id)
        hashes[entry.sha256.casefold()].append(entry)
        suffix = Path(entry.relative_path).suffix.casefold()
        if suffix not in supported:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "unsupported_extension",
                    f"Extension {suffix or '<none>'} is not supported.",
                )
            )
        if source_format_for_path(Path(entry.relative_path)) != entry.source_format:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "source_format_mismatch",
                    "source_format does not match relative_path.",
                )
            )
        if entry.document_id in excluded:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "gold_document_excluded",
                    "Gold compatibility document must not enter V2 processing.",
                )
            )
        if entry.parent_document_id and entry.parent_document_id not in document_ids:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "parent_document_missing",
                    f"Parent {entry.parent_document_id} is not present.",
                )
            )
        source_path = _resolve_corpus_path(corpus_root, entry.relative_path)
        if not source_path.is_file():
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "source_file_missing",
                    "relative_path does not identify a readable file.",
                )
            )
            continue
        actual_size = source_path.stat().st_size
        if actual_size != entry.file_size_bytes:
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "file_size_mismatch",
                    f"Manifest size {entry.file_size_bytes} != actual {actual_size}.",
                )
            )
        actual_hash = sha256_file(source_path)
        if actual_hash.casefold() != entry.sha256.casefold():
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "sha256_mismatch",
                    "Manifest SHA-256 does not match source content.",
                )
            )
        if is_excluded_gold_hash(actual_hash, config):
            issues.append(
                _entry_issue(
                    entry,
                    row_number,
                    "gold_source_hash_excluded",
                    "Source bytes match a frozen Gold document and cannot enter corpus-v2.",
                )
            )
    duplicate_groups = {
        digest: [entry.document_id for entry in group]
        for digest, group in hashes.items()
        if len(group) > 1
    }
    for digest, ids in duplicate_groups.items():
        if len(set(ids)) > 1:
            issues.append(
                ManifestValidationIssue(
                    code="duplicate_hash_multiple_ids",
                    message=(
                        f"SHA-256 {digest} maps to multiple IDs; duplicate content "
                        "must retain one stable document_id."
                    ),
                )
            )
    return (
        ManifestValidationReport(
            manifest_path=report_path,
            valid=not issues,
            entry_count=len(entries),
            issues=issues,
            duplicate_groups=duplicate_groups,
        ),
        entries,
    )


def discover_corpus_entries(
    *,
    corpus_root: Path,
    config: LiteratureV2Config,
    existing_entries: list[CorpusManifestEntry],
) -> tuple[list[CorpusManifestEntry], dict[str, list[str]]]:
    """Build a proposal while preserving existing IDs by content hash."""

    supported = {suffix.casefold() for suffix in config.supported_extensions}
    existing_by_hash = {entry.sha256.casefold(): entry for entry in existing_entries}
    proposed_by_hash: dict[str, CorpusManifestEntry] = {}
    duplicates: dict[str, list[str]] = defaultdict(list)
    candidates = sorted(
        path
        for path in corpus_root.rglob("*")
        if path.is_file()
        and path.suffix.casefold() in supported
        and not any(part in _GENERATED_DIRECTORIES for part in path.relative_to(corpus_root).parts)
    )
    for path in candidates:
        digest = sha256_file(path)
        relative_path = path.relative_to(corpus_root).as_posix()
        if digest in proposed_by_hash:
            duplicates[digest].append(relative_path)
            continue
        existing = existing_by_hash.get(digest)
        if existing is not None:
            proposed_by_hash[digest] = existing.model_copy(
                update={
                    "original_file_name": path.name,
                    "relative_path": relative_path,
                    "file_size_bytes": path.stat().st_size,
                }
            )
            if existing.relative_path != relative_path:
                duplicates[digest].append(existing.relative_path)
            continue
        if is_excluded_gold_hash(digest, config):
            excluded_id = _excluded_document_id_for_hash(digest, config)
            proposed_by_hash[digest] = CorpusManifestEntry(
                document_id=excluded_id,
                original_file_name=path.name,
                relative_path=relative_path,
                sha256=digest,
                file_size_bytes=path.stat().st_size,
                language=DocumentLanguage.UNKNOWN,
                document_type=DocumentType.UNKNOWN,
                status=ManifestStatus.EXCLUDED_GOLD,
                source_format=source_format_for_path(path),
                notes="Excluded frozen Gold compatibility source.",
            )
            continue
        document_type = DocumentType.UNKNOWN
        proposed_by_hash[digest] = CorpusManifestEntry(
            document_id=stable_document_id(document_type, digest),
            original_file_name=path.name,
            relative_path=relative_path,
            sha256=digest,
            file_size_bytes=path.stat().st_size,
            language=DocumentLanguage.UNKNOWN,
            document_type=document_type,
            status=ManifestStatus.PENDING,
            source_format=source_format_for_path(path),
        )
    return list(proposed_by_hash.values()), dict(duplicates)


def write_manifest(path: Path, entries: list[CorpusManifestEntry]) -> None:
    """Write a proposal; callers must never pass the maintained manifest path."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS, lineterminator="\n")
        writer.writeheader()
        for entry in entries:
            row = entry.model_dump(mode="json")
            writer.writerow(
                {
                    key: ("" if row.get(key) is None else _csv_value(row[key]))
                    for key in MANIFEST_FIELDS
                }
            )
    temporary.replace(path)


def stable_document_id(document_type: DocumentType, sha256: str) -> str:
    return f"{_PREFIXES[document_type]}-{sha256[:12].upper()}"


def source_format_for_path(path: Path) -> SourceFormat:
    suffix = path.suffix.casefold()
    if suffix == ".pdf":
        return SourceFormat.PDF
    if suffix == ".docx":
        return SourceFormat.DOCX
    if suffix == ".txt":
        return SourceFormat.TXT
    if suffix in {".md", ".markdown"}:
        return SourceFormat.MARKDOWN
    raise ValueError(f"Unsupported literature source extension: {suffix or '<none>'}")


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def is_excluded_gold_hash(digest: str, config: LiteratureV2Config) -> bool:
    """Match source bytes against configured full hashes or explicit prefixes."""

    normalized = digest.casefold()
    return any(
        normalized.startswith(excluded)
        for excluded in config.gold_compatibility.excluded_source_hashes
    )


def _excluded_document_id_for_hash(
    digest: str,
    config: LiteratureV2Config,
) -> str:
    prefix = digest[:12].upper()
    return next(
        (
            document_id
            for document_id in config.gold_compatibility.excluded_document_ids
            if document_id.endswith(prefix)
        ),
        f"GOLD-{prefix}",
    )


def _row_payload(row: dict[str, str | None]) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    boolean_fields = {
        "has_supporting_information",
        "is_scanned",
        "gold_candidate",
    }
    integer_fields = {"file_size_bytes", "priority"}
    float_fields = {"classification_confidence"}
    for key, raw in row.items():
        if key is None or raw is None:
            continue
        value = raw.strip()
        if value == "":
            continue
        if key in boolean_fields:
            payload[key] = _parse_bool(value)
        elif key in integer_fields:
            payload[key] = int(value)
        elif key in float_fields:
            payload[key] = float(value)
        else:
            payload[key] = value
    if "source_format" not in payload and "relative_path" in payload:
        payload["source_format"] = source_format_for_path(Path(payload["relative_path"]))
    return payload


def _parse_bool(value: str) -> bool:
    folded = value.casefold()
    if folded in {"true", "1", "yes"}:
        return True
    if folded in {"false", "0", "no"}:
        return False
    raise ValueError(f"Invalid boolean value: {value}")


def _csv_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _entry_issue(
    entry: CorpusManifestEntry,
    row_number: int,
    code: str,
    message: str,
) -> ManifestValidationIssue:
    return ManifestValidationIssue(
        code=code,
        message=message,
        row_number=row_number,
        document_id=entry.document_id,
        relative_path=entry.relative_path,
    )


def _resolve_corpus_path(corpus_root: Path, relative_path: str) -> Path:
    root = corpus_root.resolve()
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Manifest relative_path escapes corpus root.")
    return path


def _project_relative(path: Path, project_root: Path) -> str:
    resolved = path.resolve()
    root = project_root.resolve()
    return resolved.relative_to(root).as_posix() if resolved.is_relative_to(root) else path.name
