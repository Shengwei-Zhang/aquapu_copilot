"""Read-only PDF and DOCX structural preflight tests."""

from pathlib import Path
from zipfile import ZipFile

import pymupdf
from docx import Document

from backend.domain.literature_v2 import SourceFormat
from backend.services.literature.file_integrity import (
    FileIntegrityStatus,
    preflight_source_file,
)


def test_pdf_preflight_checks_eof_xref_and_page_readability(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "synthetic")
    document.save(path)
    document.close()

    report = preflight_source_file(path, SourceFormat.PDF)

    assert report.status == FileIntegrityStatus.VALID
    assert report.checks == {
        "pdf_eof_marker": True,
        "pdf_xref_readable": True,
        "pdf_pages_readable": True,
    }


def test_truncated_pdf_is_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "truncated.pdf"
    path.write_bytes(b"%PDF-1.7\ntruncated")

    report = preflight_source_file(path, SourceFormat.PDF)

    assert report.status == FileIntegrityStatus.CORRUPT
    assert not report.checks["pdf_eof_marker"]


def test_readable_pdf_missing_eof_is_recoverable(tmp_path: Path) -> None:
    path = tmp_path / "missing-eof.pdf"
    document = pymupdf.open()
    document.new_page().insert_text((72, 72), "synthetic")
    document.save(path)
    document.close()
    raw = path.read_bytes().rstrip()
    if raw.endswith(b"%%EOF"):
        path.write_bytes(raw[: -len(b"%%EOF")])

    report = preflight_source_file(path, SourceFormat.PDF)

    assert report.status == FileIntegrityStatus.RECOVERABLE
    assert report.checks["pdf_eof_marker"] is False
    assert report.checks["pdf_xref_readable"] is True
    assert report.checks["pdf_pages_readable"] is True
    assert report.issues == ["PDF EOF marker is missing"]


def test_docx_preflight_checks_central_directory_crc_and_document_xml(
    tmp_path: Path,
) -> None:
    path = tmp_path / "synthetic.docx"
    document = Document()
    document.add_paragraph("synthetic")
    document.save(path)

    report = preflight_source_file(path, SourceFormat.DOCX)

    assert report.status == FileIntegrityStatus.VALID
    assert report.checks["docx_central_directory_readable"]
    assert report.checks["docx_crc_valid"]
    assert report.checks["docx_document_xml_present"]


def test_docx_without_document_xml_is_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "missing-document.docx"
    with ZipFile(path, "w") as archive:
        archive.writestr("[Content_Types].xml", "<Types/>")

    report = preflight_source_file(path, SourceFormat.DOCX)

    assert report.status == FileIntegrityStatus.CORRUPT
    assert not report.checks["docx_document_xml_present"]
