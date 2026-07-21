"""Text extraction and structure-aware chunking for knowledge documents."""

import io
import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf
from docx import Document

from backend.core.exceptions import ImportFileError
from backend.domain.documents import DocumentChunkPreview


@dataclass(frozen=True)
class ParsedSegment:
    """A source segment with optional page and section provenance."""

    text: str
    page_number: int | None
    section: str | None


@dataclass(frozen=True)
class ParsedDocument:
    """Extracted source content before chunking."""

    segments: list[ParsedSegment]
    page_count: int
    warnings: list[str]


def parse_document(content: bytes, filename: str) -> ParsedDocument:
    """Extract text from supported files without OCR or instruction execution."""

    suffix = Path(filename).suffix.lower()
    if not content:
        raise ImportFileError("The uploaded document is empty.")
    if suffix == ".pdf":
        return _parse_pdf(content)
    if suffix == ".docx":
        return _parse_docx(content)
    if suffix in {".txt", ".md"}:
        return _parse_text(content)
    raise ImportFileError("Only text-based PDF, DOCX, TXT, and Markdown are supported.")


def chunk_document(
    parsed: ParsedDocument,
    *,
    chunk_size: int = 600,
    overlap: int = 100,
) -> list[DocumentChunkPreview]:
    """Split source segments into bounded token windows with provenance."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Chunk size and overlap configuration is invalid.")
    chunks: list[DocumentChunkPreview] = []
    for segment in parsed.segments:
        tokens = list(re.finditer(r"\S+", segment.text))
        start = 0
        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            text = segment.text[tokens[start].start() : tokens[end - 1].end()].strip()
            if text:
                chunks.append(
                    DocumentChunkPreview(
                        chunk_index=len(chunks),
                        page_number=segment.page_number,
                        section=segment.section,
                        token_count=end - start,
                        text=text,
                    )
                )
            if end == len(tokens):
                break
            start = end - overlap
    if not chunks:
        raise ImportFileError("No machine-readable text was found; scanned documents require OCR.")
    return chunks


def _parse_pdf(content: bytes) -> ParsedDocument:
    try:
        document: pymupdf.Document = pymupdf.open(  # type: ignore[no-untyped-call]
            stream=content,
            filetype="pdf",
        )
    except Exception as exc:
        raise ImportFileError("The PDF document could not be read.") from exc
    segments: list[ParsedSegment] = []
    for index in range(document.page_count):
        page: pymupdf.Page = document.load_page(index)  # type: ignore[no-untyped-call]
        text = page.get_text("text").strip()  # type: ignore[no-untyped-call]
        if text:
            segments.append(
                ParsedSegment(
                    text=text,
                    page_number=index + 1,
                    section=_first_heading(text),
                )
            )
    page_count = document.page_count
    document.close()  # type: ignore[no-untyped-call]
    warnings = []
    if len(segments) < page_count:
        warnings.append("One or more pages contained no machine-readable text and were skipped.")
    return ParsedDocument(
        segments=segments,
        page_count=max(page_count, 1),
        warnings=warnings,
    )


def _parse_docx(content: bytes) -> ParsedDocument:
    try:
        document = Document(io.BytesIO(content))
    except Exception as exc:
        raise ImportFileError("The DOCX document could not be read.") from exc

    segments: list[ParsedSegment] = []
    section = "Document"
    buffer: list[str] = []
    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        if paragraph.style and paragraph.style.name.lower().startswith("heading"):
            if buffer:
                segments.append(
                    ParsedSegment(text="\n\n".join(buffer), page_number=None, section=section)
                )
                buffer = []
            section = text
        else:
            buffer.append(text)
    if buffer:
        segments.append(ParsedSegment(text="\n\n".join(buffer), page_number=None, section=section))
    return ParsedDocument(segments=segments, page_count=1, warnings=[])


def _parse_text(content: bytes) -> ParsedDocument:
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ImportFileError("Text and Markdown documents must use UTF-8.") from exc
    segments: list[ParsedSegment] = []
    current_section = "Document"
    buffer: list[str] = []
    for line in text.splitlines():
        heading_match = re.match(r"^\s{0,3}#{1,6}\s+(.+)$", line)
        if heading_match:
            if buffer and "\n".join(buffer).strip():
                segments.append(
                    ParsedSegment(
                        text="\n".join(buffer).strip(),
                        page_number=None,
                        section=current_section,
                    )
                )
            current_section = heading_match.group(1).strip()
            buffer = []
        else:
            buffer.append(line)
    if buffer and "\n".join(buffer).strip():
        segments.append(
            ParsedSegment(
                text="\n".join(buffer).strip(),
                page_number=None,
                section=current_section,
            )
        )
    return ParsedDocument(segments=segments, page_count=1, warnings=[])


def _first_heading(text: str) -> str | None:
    for line in text.splitlines():
        stripped = line.strip()
        if 3 <= len(stripped) <= 100:
            return stripped
    return None
