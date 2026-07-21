"""Typed readers for deterministic PDF corpus artifacts."""

import csv
import json
import re
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            parsed = json.loads(line)
            if not isinstance(parsed, dict):
                raise ValueError(f"{path} contains a non-object JSONL record")
            records.append(parsed)
    return records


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
