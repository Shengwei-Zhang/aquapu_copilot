"""Typed readers for deterministic PDF corpus artifacts."""

import csv
import hashlib
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.domain.literature_v2 import (
    LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
    LITERATURE_V2_ARTIFACT_VERSION,
    LITERATURE_V2_LOCATOR_VERSION,
    LITERATURE_V2_NORMALIZATION_VERSION,
    LITERATURE_V2_PARSE_ARTIFACT_TYPE,
    LITERATURE_V2_SCHEMA_VERSION,
    ArtifactExecutionProvenance,
    ArtifactValidationStatus,
    DocumentProfile,
    ParsedDocumentArtifact,
    ParseRunSummary,
    SourceBlock,
    SourceDocument,
    SourcePage,
    SourceTable,
    TextCorrection,
    V2ArtifactFile,
    V2ArtifactManifest,
    V2ArtifactValidationReport,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION

V2_REQUIRED_FILES = frozenset(
    {
        "source_document.json",
        "document_profile.json",
        "parse_summary.json",
        "pages.jsonl",
        "blocks.jsonl",
        "tables.jsonl",
        "corrections.jsonl",
    }
)


class CorpusManifestRecord(BaseModel):
    """Deterministic manifest fields produced by the corpus parser."""

    document_id: str
    sha256: str
    filename: str
    relative_path: str
    file_size: int
    page_count: int
    text_native: bool
    needs_ocr: bool
    duplicate_of: str | None = None
    parse_status: str
    parser_used: str
    parse_quality_score: float
    title: str | None = None
    authors: str | None = None
    year: int | None = None
    document_type: str | None = None
    journal_or_university: str | None = None
    doi: str | None = None
    relevance_status: str | None = None


class PageArtifact(BaseModel):
    """Text extracted deterministically from one PDF page."""

    document_id: str
    page_number: int = Field(ge=1)
    pdf_page_index: int | None = Field(default=None, ge=0)
    printed_page_label: str | None = None
    text: str
    character_count: int


class TableArtifact(BaseModel):
    """One parser-derived table and source location."""

    document_id: str
    table_id: str
    page_number: int = Field(ge=1)
    title: str | None = None
    rows: list[list[str | None]]
    source_text: str | None = None


def read_manifest(path: Path) -> list[CorpusManifestRecord]:
    """Read the Phase 1 CSV manifest without mutating deterministic fields."""

    with path.open(encoding="utf-8-sig", newline="") as stream:
        return [
            CorpusManifestRecord.model_validate(
                {
                    key: None if value == "" and key in _NULLABLE_FIELDS else value
                    for key, value in row.items()
                }
            )
            for row in csv.DictReader(stream)
        ]


def read_pages(interim_dir: Path, document_id: str) -> list[PageArtifact]:
    """Read a document's page-level JSONL artifact."""

    path = interim_dir / document_id / "pages.jsonl"
    if not path.exists():
        path = interim_dir / "pages.jsonl"
    pages = [PageArtifact.model_validate(item) for item in _read_jsonl(path)]
    printed_page_count = _printed_page_count(pages)
    return [
        page.model_copy(
            update={
                "pdf_page_index": index,
                "printed_page_label": (
                    str(index + 1)
                    if printed_page_count is not None and index < printed_page_count
                    else page.printed_page_label
                ),
            }
        )
        for index, page in enumerate(pages)
    ]


def _printed_page_count(pages: list[PageArtifact]) -> int | None:
    if not pages:
        return None
    match = re.search(r"\(\s*1\s+of\s+(\d+)\s*\)", pages[0].text, re.IGNORECASE)
    if match is None:
        return None
    count = int(match.group(1))
    return count if 1 <= count <= len(pages) else None


def read_tables(interim_dir: Path, document_id: str) -> list[TableArtifact]:
    """Read a document's table-level JSONL artifact."""

    path = interim_dir / document_id / "tables.jsonl"
    if not path.exists():
        path = interim_dir / "tables.jsonl"
    if not path.exists():
        return []
    return [TableArtifact.model_validate(item) for item in _read_jsonl(path)]


def write_json(path: Path, value: Any) -> None:
    """Write a UTF-8 review artifact atomically."""

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def append_jsonl(path: Path, value: Any) -> None:
    """Append one auditable record to a JSONL file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False) + "\n")


def write_v2_parsed_artifact(
    artifact: ParsedDocumentArtifact,
    *,
    parsed_root: Path,
    execution_provenance: ArtifactExecutionProvenance = ArtifactExecutionProvenance.MOCK_LOCAL,
) -> Path:
    """Write one formal, isolated corpus-v2 document artifact set."""

    output_dir = parsed_root / artifact.source_document.document_id
    output_dir.mkdir(parents=True, exist_ok=True)
    for logical_index, page in enumerate(artifact.pages):
        if page.source_page_id is None:
            suffix = page.page_index if page.page_index is not None else f"logical-{logical_index}"
            page.source_page_id = f"PAGE-{artifact.source_document.document_id}-{suffix}"
    files: list[V2ArtifactFile] = []
    json_outputs = {
        "source_document.json": artifact.source_document.model_dump(mode="json"),
        "document_profile.json": artifact.profile.model_dump(mode="json"),
        "parse_summary.json": artifact.summary.model_dump(mode="json"),
    }
    for filename, payload in json_outputs.items():
        path = output_dir / filename
        write_json(path, payload)
        files.append(_v2_file_record(path, output_dir, 1))
    jsonl_outputs: dict[str, Sequence[BaseModel]] = {
        "pages.jsonl": artifact.pages,
        "blocks.jsonl": artifact.blocks,
        "tables.jsonl": artifact.tables,
        "corrections.jsonl": artifact.corrections,
    }
    for filename, records in jsonl_outputs.items():
        path = output_dir / filename
        _write_jsonl_atomic(path, records)
        files.append(_v2_file_record(path, output_dir, len(records)))
    manifest = V2ArtifactManifest(
        document_id=artifact.source_document.document_id,
        source_checksum=artifact.source_document.sha256,
        source_hash=artifact.source_document.sha256,
        parser_version=artifact.parser_version,
        files=files,
        artifact_type=LITERATURE_V2_PARSE_ARTIFACT_TYPE,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        locator_version=LITERATURE_V2_LOCATOR_VERSION,
        artifact_contract_version=LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
        normalization_version=LITERATURE_V2_NORMALIZATION_VERSION,
        execution_provenance=execution_provenance,
    )
    write_json(
        output_dir / "artifact_manifest.json",
        manifest.model_dump(mode="json"),
    )
    return output_dir


def read_v2_parsed_artifact(artifact_dir: Path) -> ParsedDocumentArtifact:
    """Read one checksum-validated V2 parse artifact set."""

    report = validate_v2_artifact_directory(artifact_dir)
    if not report.passed:
        raise ValueError(
            f"V2 parsed artifact is not readable: {report.status.value}: {'; '.join(report.issues)}"
        )
    source = SourceDocument.model_validate(
        json.loads((artifact_dir / "source_document.json").read_text(encoding="utf-8"))
    )
    profile = DocumentProfile.model_validate(
        json.loads((artifact_dir / "document_profile.json").read_text(encoding="utf-8"))
    )
    summary = ParseRunSummary.model_validate(
        json.loads((artifact_dir / "parse_summary.json").read_text(encoding="utf-8"))
    )
    manifest = V2ArtifactManifest.model_validate_json(
        (artifact_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    return ParsedDocumentArtifact(
        source_document=source,
        profile=profile,
        pages=[
            SourcePage.model_validate(item) for item in _read_jsonl(artifact_dir / "pages.jsonl")
        ],
        blocks=[
            SourceBlock.model_validate(item) for item in _read_jsonl(artifact_dir / "blocks.jsonl")
        ],
        tables=[
            SourceTable.model_validate(item) for item in _read_jsonl(artifact_dir / "tables.jsonl")
        ],
        corrections=[
            TextCorrection.model_validate(item)
            for item in _read_jsonl(artifact_dir / "corrections.jsonl")
        ],
        summary=summary,
        parser_version=manifest.parser_version,
    )


def validate_v2_artifact_directory(
    artifact_dir: Path,
    *,
    excluded_gold_hashes: Sequence[str] = (),
) -> V2ArtifactValidationReport:
    """Validate one V2 child artifact set for the canonical manifest service."""

    manifest_path = artifact_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.INCOMPLETE,
            {"manifest_exists": False},
            ["artifact_manifest.json is missing"],
        )
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.CORRUPT,
            {"manifest_readable": False},
            [f"Artifact manifest is unreadable: {type(exc).__name__}"],
        )
    if not isinstance(raw, dict):
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.CORRUPT,
            {"manifest_object": False},
            ["Artifact manifest must be a JSON object"],
        )
    document_id = str(raw.get("document_id") or "") or None
    contract_version = raw.get("artifact_contract_version")
    if contract_version not in {None, LITERATURE_V2_ARTIFACT_CONTRACT_VERSION}:
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.INCOMPATIBLE,
            {"artifact_contract_supported": False},
            [f"Unsupported artifact_contract_version: {contract_version}"],
            document_id=document_id,
        )
    formal = contract_version is not None
    if formal:
        required_versions = {
            "schema_version": LITERATURE_V2_SCHEMA_VERSION,
            "artifact_version": LITERATURE_V2_ARTIFACT_VERSION,
            "field_dictionary_version": PU_FIELD_DICTIONARY_VERSION,
            "locator_version": LITERATURE_V2_LOCATOR_VERSION,
            "artifact_contract_version": LITERATURE_V2_ARTIFACT_CONTRACT_VERSION,
            "normalization_version": LITERATURE_V2_NORMALIZATION_VERSION,
            "artifact_type": LITERATURE_V2_PARSE_ARTIFACT_TYPE,
        }
        missing = [
            key
            for key in (*required_versions, "source_hash", "execution_provenance")
            if not raw.get(key)
        ]
        if missing:
            return _v2_report(
                artifact_dir,
                ArtifactValidationStatus.INCOMPLETE,
                {"required_versions_present": False},
                [f"Missing formal version fields: {', '.join(missing)}"],
                document_id=document_id,
            )
        mismatched = {
            key: (raw.get(key), expected)
            for key, expected in required_versions.items()
            if raw.get(key) != expected
        }
        if mismatched:
            return _v2_report(
                artifact_dir,
                ArtifactValidationStatus.INCOMPATIBLE,
                {"version_matrix_compatible": False},
                [
                    "; ".join(
                        f"{key}={actual!r}, expected={expected!r}"
                        for key, (actual, expected) in mismatched.items()
                    )
                ],
                document_id=document_id,
            )
    try:
        manifest = V2ArtifactManifest.model_validate(raw)
    except ValueError as exc:
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.CORRUPT,
            {"manifest_schema_valid": False},
            [f"Artifact manifest schema is invalid: {exc}"],
            document_id=document_id,
        )
    source_hash = (manifest.source_hash or manifest.source_checksum).casefold()
    source_document_path = artifact_dir / "source_document.json"
    try:
        source_payload = json.loads(source_document_path.read_text(encoding="utf-8"))
        source_document_hash = (
            str(source_payload.get("sha256") or "").casefold()
            if isinstance(source_payload, dict)
            else ""
        )
    except (OSError, ValueError):
        source_document_hash = ""
    if not source_document_hash:
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.INCOMPLETE,
            {"source_document_hash_present": False},
            ["source_document.json is missing, unreadable, or has no sha256"],
            document_id=manifest.document_id,
        )
    if source_document_hash != source_hash:
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.CORRUPT,
            {"source_hash_matches_source_document": False},
            ["source_hash does not match source_document.json"],
            document_id=manifest.document_id,
        )
    if any(source_hash.startswith(value.casefold()) for value in excluded_gold_hashes):
        return _v2_report(
            artifact_dir,
            ArtifactValidationStatus.EXCLUDED_GOLD,
            {"gold_source_excluded": True},
            ["Artifact source bytes match frozen Gold content"],
            document_id=manifest.document_id,
        )

    checks: dict[str, bool] = {}
    issues: list[str] = []
    file_records = {item.relative_path: item for item in manifest.files}
    missing_required = sorted(V2_REQUIRED_FILES - set(file_records))
    checks["required_files_registered"] = not missing_required
    if missing_required:
        issues.append(f"Required files are not registered: {', '.join(missing_required)}")
    for relative_path, record in file_records.items():
        path = artifact_dir / relative_path
        if not path.is_file():
            checks[f"file_exists:{relative_path}"] = False
            issues.append(f"Registered child file is missing: {relative_path}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        checksum_ok = digest.casefold() == record.sha256.casefold()
        checks[f"checksum:{relative_path}"] = checksum_ok
        if not checksum_ok:
            issues.append(f"Checksum mismatch: {relative_path}")
        try:
            count = _artifact_record_count(path)
        except (OSError, ValueError) as exc:
            checks[f"readable:{relative_path}"] = False
            issues.append(f"Unreadable child artifact {relative_path}: {type(exc).__name__}")
            continue
        count_ok = count == record.record_count
        checks[f"record_count:{relative_path}"] = count_ok
        if not count_ok:
            issues.append(
                f"Record count mismatch for {relative_path}: "
                f"manifest={record.record_count}, actual={count}"
            )
    if missing_required or any("missing" in issue.casefold() for issue in issues):
        status = ArtifactValidationStatus.INCOMPLETE
    elif issues:
        status = ArtifactValidationStatus.CORRUPT
    else:
        locator_issues = _validate_v2_locator_integrity(artifact_dir)
        evidence_issues = _validate_v2_evidence_references(artifact_dir, file_records)
        issues.extend(locator_issues)
        issues.extend(evidence_issues)
        checks["locator_integrity"] = not locator_issues
        checks["evidence_reference_integrity"] = not evidence_issues
        status = (
            ArtifactValidationStatus.CORRUPT
            if issues
            else (
                ArtifactValidationStatus.VALID if formal else ArtifactValidationStatus.VALID_LEGACY
            )
        )
    if formal:
        checks["source_hash_matches_source_document"] = True
        provenance_ok = manifest.execution_provenance is not None
        if manifest.execution_provenance == ArtifactExecutionProvenance.PROVIDER:
            provenance_ok = bool(
                manifest.provider_name
                and manifest.prompt_version
                and manifest.routing_policy_version
            )
        checks["execution_provenance_complete"] = provenance_ok
        if not provenance_ok:
            issues.append("Execution/provider provenance is incomplete")
            status = ArtifactValidationStatus.INCOMPLETE
    return _v2_report(
        artifact_dir,
        status,
        checks,
        issues,
        document_id=manifest.document_id,
    )


def _write_jsonl_atomic(path: Path, records: Sequence[BaseModel]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for record in records:
            payload = record.model_dump(mode="json")
            stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
    temporary.replace(path)


def _v2_file_record(path: Path, root: Path, record_count: int) -> V2ArtifactFile:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return V2ArtifactFile(
        relative_path=path.relative_to(root).as_posix(),
        sha256=digest.hexdigest(),
        record_count=record_count,
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"{path} contains a non-object JSONL record")
            records.append(parsed)
    return records


def _artifact_record_count(path: Path) -> int:
    if path.suffix.casefold() == ".jsonl":
        return len(_read_jsonl(path))
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, (dict, list)):
        raise ValueError("JSON child artifact must contain an object or array")
    return 1


def _validate_v2_locator_integrity(artifact_dir: Path) -> list[str]:
    try:
        pages = [
            SourcePage.model_validate(item) for item in _read_jsonl(artifact_dir / "pages.jsonl")
        ]
        blocks = [
            SourceBlock.model_validate(item) for item in _read_jsonl(artifact_dir / "blocks.jsonl")
        ]
        tables = [
            SourceTable.model_validate(item) for item in _read_jsonl(artifact_dir / "tables.jsonl")
        ]
    except (OSError, ValueError) as exc:
        return [f"Locator artifacts are unreadable: {type(exc).__name__}: {exc}"]
    issues: list[str] = []
    page_ids = {page.source_page_id for page in pages if page.source_page_id}
    if len(page_ids) != sum(page.source_page_id is not None for page in pages):
        issues.append("source_page_id values are not unique")
    page_indexes = {page.page_index for page in pages}
    block_ids = {block.block_id for block in blocks}
    if len(block_ids) != len(blocks):
        issues.append("block_id values are not unique")
    for block in blocks:
        if block.page_index is not None and block.page_index not in page_indexes:
            issues.append(f"Block {block.block_id} references a missing page")
        for linked in (block.previous_block_id, block.next_block_id, block.parent_block_id):
            if linked is not None and linked not in block_ids:
                issues.append(f"Block {block.block_id} references missing block {linked}")
    table_ids = {table.table_id for table in tables}
    if len(table_ids) != len(tables):
        issues.append("table_id values are not unique")
    cell_ids: set[str] = set()
    for table in tables:
        if table.block_id is not None and table.block_id not in block_ids:
            issues.append(f"Table {table.table_id} references missing block {table.block_id}")
        if table.page_index is not None and table.page_index not in page_indexes:
            issues.append(f"Table {table.table_id} references a missing page")
        for cell in table.cells:
            if cell.cell_id in cell_ids:
                issues.append(f"Duplicate source cell ID {cell.cell_id}")
            cell_ids.add(cell.cell_id)
            if cell.table_id != table.table_id:
                issues.append(f"Cell {cell.cell_id} references another table")
            if cell.page_index is not None and cell.page_index not in page_indexes:
                issues.append(f"Cell {cell.cell_id} references a missing page")
    return issues


def _validate_v2_evidence_references(
    artifact_dir: Path,
    file_records: dict[str, V2ArtifactFile],
) -> list[str]:
    if "semantic_package.json" not in file_records:
        return []
    path = artifact_dir / "semantic_package.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return [f"semantic_package.json is unreadable: {type(exc).__name__}"]
    if not isinstance(payload, dict):
        return ["semantic_package.json must contain an object"]
    anchors = payload.get("evidence_anchors", [])
    if not isinstance(anchors, list):
        return ["evidence_anchors must be a list"]
    anchor_ids = {
        str(anchor["evidence_id"])
        for anchor in anchors
        if isinstance(anchor, dict) and anchor.get("evidence_id")
    }
    issues: list[str] = []
    if len(anchor_ids) != len(anchors):
        issues.append("Evidence IDs are missing or duplicated")
    referenced: set[str] = set()
    _collect_evidence_references(payload, referenced)
    unknown = sorted(referenced - anchor_ids)
    if unknown:
        issues.append(f"Unknown evidence references: {', '.join(unknown)}")
    pages = _read_jsonl(artifact_dir / "pages.jsonl")
    blocks = _read_jsonl(artifact_dir / "blocks.jsonl")
    tables = _read_jsonl(artifact_dir / "tables.jsonl")
    page_ids = {str(page.get("source_page_id")) for page in pages if page.get("source_page_id")}
    page_indexes = {page.get("page_index") for page in pages}
    block_ids = {str(block.get("block_id")) for block in blocks}
    table_ids = {str(table.get("table_id")) for table in tables}
    cell_ids = {
        str(cell.get("cell_id"))
        for table in tables
        for cell in table.get("cells", [])
        if isinstance(cell, dict) and cell.get("cell_id")
    }
    for anchor in anchors:
        if not isinstance(anchor, dict):
            continue
        locator = anchor.get("locator")
        if not isinstance(locator, dict):
            issues.append(f"Evidence {anchor.get('evidence_id')} has no canonical locator")
            continue
        if locator.get("source_page_id") and str(locator["source_page_id"]) not in page_ids:
            issues.append(f"Evidence {anchor.get('evidence_id')} references a missing page ID")
        if (
            locator.get("pdf_page_index") is not None
            and locator["pdf_page_index"] not in page_indexes
        ):
            issues.append(f"Evidence {anchor.get('evidence_id')} references a missing page index")
        if locator.get("source_block_id") and str(locator["source_block_id"]) not in block_ids:
            issues.append(f"Evidence {anchor.get('evidence_id')} references a missing block")
        if locator.get("source_table_id") and str(locator["source_table_id"]) not in table_ids:
            issues.append(f"Evidence {anchor.get('evidence_id')} references a missing table")
        missing_cells = {
            str(cell_id)
            for cell_id in locator.get("source_cell_ids", [])
            if str(cell_id) not in cell_ids
        }
        if missing_cells:
            issues.append(f"Evidence {anchor.get('evidence_id')} references missing cells")
    return issues


def _collect_evidence_references(value: Any, target: set[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if key.endswith("evidence_ids") and isinstance(child, list):
                target.update(str(item) for item in child)
            elif key != "evidence_anchors":
                _collect_evidence_references(child, target)
    elif isinstance(value, list):
        for child in value:
            _collect_evidence_references(child, target)


def _v2_report(
    artifact_dir: Path,
    status: ArtifactValidationStatus,
    checks: dict[str, bool],
    issues: list[str],
    *,
    document_id: str | None = None,
) -> V2ArtifactValidationReport:
    return V2ArtifactValidationReport(
        document_id=document_id,
        artifact_path=artifact_dir.as_posix(),
        status=status,
        checks=checks,
        issues=issues,
    )


_NULLABLE_FIELDS = {
    "duplicate_of",
    "title",
    "authors",
    "year",
    "document_type",
    "journal_or_university",
    "doi",
    "relevance_status",
}
