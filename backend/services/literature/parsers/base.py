"""Provider-neutral parser contract and shared deterministic helpers."""

from __future__ import annotations

import hashlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Protocol

from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    ParsedDocumentArtifact,
    ParseOptions,
    ParseRunSummary,
    ParseStatus,
    SourceBlock,
    SourceDocument,
)


class LiteratureParser(Protocol):
    parser_name: str
    parser_version: str

    def supports(self, path: Path) -> bool: ...

    def parse(
        self,
        source: SourceDocument,
        *,
        options: ParseOptions,
    ) -> ParsedDocumentArtifact: ...


class ParserBase:
    """Base class that resolves only corpus-relative source paths."""

    parser_name = "literature-parser"
    parser_version = "literature-parser-v1"
    supported_suffixes: frozenset[str] = frozenset()

    def __init__(self, corpus_root: Path) -> None:
        self.corpus_root = corpus_root.expanduser().resolve()

    def supports(self, path: Path) -> bool:
        return path.suffix.casefold() in self.supported_suffixes

    def source_path(self, source: SourceDocument) -> Path:
        path = (self.corpus_root / source.relative_path).resolve()
        if not path.is_relative_to(self.corpus_root):
            raise ValueError("Source path escapes the configured corpus root.")
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def verify_source(self, source: SourceDocument) -> Path:
        path = self.source_path(source)
        checksum = sha256_file(path)
        if checksum.casefold() != source.sha256.casefold():
            raise ValueError(
                f"Source checksum mismatch for {source.document_id}: "
                f"manifest={source.sha256}, actual={checksum}"
            )
        return path


def source_document_from_entry(entry: CorpusManifestEntry) -> SourceDocument:
    return SourceDocument(
        document_id=entry.document_id,
        original_file_name=entry.original_file_name,
        relative_path=entry.relative_path,
        source_format=entry.source_format,
        sha256=entry.sha256,
        file_size_bytes=entry.file_size_bytes,
        language=entry.language,
        document_type=entry.document_type,
        parent_document_id=entry.parent_document_id,
        schema_version=entry.schema_version,
    )


def make_summary(
    *,
    source: SourceDocument,
    parser_name: str,
    parser_version: str,
    status: ParseStatus,
    started_at: datetime,
    completed_at: datetime,
    page_count: int,
    block_count: int,
    table_count: int,
    correction_count: int,
    ocr_required_page_count: int,
    failed_page_count: int,
) -> ParseRunSummary:
    return ParseRunSummary(
        document_id=source.document_id,
        parser_name=parser_name,
        parser_version=parser_version,
        source_checksum=source.sha256,
        status=status,
        page_count=page_count,
        block_count=block_count,
        table_count=table_count,
        correction_count=correction_count,
        ocr_required_page_count=ocr_required_page_count,
        failed_page_count=failed_page_count,
        started_at=started_at,
        completed_at=completed_at,
    )


def link_blocks(blocks: list[SourceBlock]) -> None:
    """Populate deterministic previous/next links in reading order."""

    for index, block in enumerate(blocks):
        block.previous_block_id = blocks[index - 1].block_id if index else None
        block.next_block_id = blocks[index + 1].block_id if index + 1 < len(blocks) else None


def stable_id(prefix: str, *parts: object) -> str:
    payload = "|".join(str(part) for part in parts)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20].upper()
    return f"{prefix}-{digest}"


def checksum_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> datetime:
    return datetime.now(UTC)
