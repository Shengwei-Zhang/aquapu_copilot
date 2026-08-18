"""Read-only PDF/DOCX preflight checks for Literature V2 sources."""

from __future__ import annotations

from enum import StrEnum
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import pymupdf
from pydantic import BaseModel, Field

from backend.domain.literature_v2 import SourceFormat


class FileIntegrityStatus(StrEnum):
    VALID = "valid"
    RECOVERABLE = "recoverable"
    CORRUPT_OR_TRUNCATED = "corrupt_or_truncated"
    CORRUPT = "corrupt_or_truncated"
    ENCRYPTED = "encrypted"
    UNSUPPORTED = "unsupported"


class FileIntegrityReport(BaseModel):
    path: str
    source_format: SourceFormat
    status: FileIntegrityStatus
    checks: dict[str, bool] = Field(default_factory=dict)
    issues: list[str] = Field(default_factory=list)


def preflight_source_file(path: Path, source_format: SourceFormat) -> FileIntegrityReport:
    """Run bounded structural checks without parsing semantic content."""

    if source_format == SourceFormat.PDF:
        return _preflight_pdf(path)
    if source_format == SourceFormat.DOCX:
        return _preflight_docx(path)
    return FileIntegrityReport(
        path=path.as_posix(),
        source_format=source_format,
        status=FileIntegrityStatus.UNSUPPORTED,
        checks={},
        issues=["Structural preflight is defined only for PDF and DOCX"],
    )


def _preflight_pdf(path: Path) -> FileIntegrityReport:
    checks: dict[str, bool] = {}
    issues: list[str] = []
    try:
        content = path.read_bytes()
    except OSError as exc:
        return _corrupt(path, SourceFormat.PDF, {}, [f"PDF read failed: {exc}"])
    checks["pdf_eof_marker"] = content.rstrip().endswith(b"%%EOF")
    if not checks["pdf_eof_marker"]:
        issues.append("PDF EOF marker is missing")
    try:
        document = pymupdf.open(path)  # type: ignore[no-untyped-call]
    except Exception as exc:
        return _corrupt(
            path,
            SourceFormat.PDF,
            checks,
            [*issues, f"PDF open/xref failed: {type(exc).__name__}: {exc}"],
        )
    try:
        if document.needs_pass:
            return FileIntegrityReport(
                path=path.as_posix(),
                source_format=SourceFormat.PDF,
                status=FileIntegrityStatus.ENCRYPTED,
                checks={**checks, "pdf_encrypted": True},
                issues=[*issues, "PDF is encrypted and requires a password"],
            )
        checks["pdf_xref_readable"] = document.xref_length() > 0  # type: ignore[no-untyped-call]
        if not checks["pdf_xref_readable"]:
            issues.append("PDF xref table is empty")
        unreadable_pages: list[int] = []
        for page_index in range(document.page_count):
            try:
                page = document.load_page(page_index)  # type: ignore[no-untyped-call]
                _ = page.rect
            except Exception:
                unreadable_pages.append(page_index)
        checks["pdf_pages_readable"] = not unreadable_pages
        if unreadable_pages:
            issues.append(f"Unreadable PDF pages: {unreadable_pages}")
    finally:
        document.close()  # type: ignore[no-untyped-call]
    # Missing %%EOF alone is common in otherwise readable native-text PDFs.
    # Keep those recoverable when xref/pages open; hard-fail only for structural damage.
    eof_only = issues == ["PDF EOF marker is missing"]
    xref_ok = bool(checks.get("pdf_xref_readable"))
    pages_ok = bool(checks.get("pdf_pages_readable"))
    if not issues:
        status = FileIntegrityStatus.VALID
    elif eof_only and xref_ok and pages_ok:
        status = FileIntegrityStatus.RECOVERABLE
    else:
        status = FileIntegrityStatus.CORRUPT_OR_TRUNCATED
    return FileIntegrityReport(
        path=path.as_posix(),
        source_format=SourceFormat.PDF,
        status=status,
        checks=checks,
        issues=issues,
    )


def _preflight_docx(path: Path) -> FileIntegrityReport:
    checks: dict[str, bool] = {}
    issues: list[str] = []
    try:
        with ZipFile(path) as archive:
            names = set(archive.namelist())
            checks["docx_central_directory_readable"] = True
            bad_member = archive.testzip()
            checks["docx_crc_valid"] = bad_member is None
            if bad_member is not None:
                issues.append(f"DOCX CRC failed for {bad_member}")
            checks["docx_document_xml_present"] = "word/document.xml" in names
            if not checks["docx_document_xml_present"]:
                issues.append("DOCX word/document.xml is missing")
            elif not archive.read("word/document.xml").strip():
                checks["docx_document_xml_present"] = False
                issues.append("DOCX word/document.xml is empty")
    except (OSError, BadZipFile, RuntimeError) as exc:
        return _corrupt(
            path,
            SourceFormat.DOCX,
            checks,
            [*issues, f"DOCX central directory failed: {type(exc).__name__}: {exc}"],
        )
    return FileIntegrityReport(
        path=path.as_posix(),
        source_format=SourceFormat.DOCX,
        status=(
            FileIntegrityStatus.VALID if not issues else FileIntegrityStatus.CORRUPT_OR_TRUNCATED
        ),
        checks=checks,
        issues=issues,
    )


def _corrupt(
    path: Path,
    source_format: SourceFormat,
    checks: dict[str, bool],
    issues: list[str],
) -> FileIntegrityReport:
    return FileIntegrityReport(
        path=path.as_posix(),
        source_format=source_format,
        status=FileIntegrityStatus.CORRUPT_OR_TRUNCATED,
        checks=checks,
        issues=issues,
    )
