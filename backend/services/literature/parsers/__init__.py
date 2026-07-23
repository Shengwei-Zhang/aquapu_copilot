"""Parser registry for Literature V2 source formats."""

from pathlib import Path

from backend.domain.literature_v2 import (
    PageQualityConfig,
    SourceDocument,
    SourceFormat,
)
from backend.services.literature.parsers.base import LiteratureParser
from backend.services.literature.parsers.docx import DOCXLiteratureParser
from backend.services.literature.parsers.ocr import OCRAdapter
from backend.services.literature.parsers.pdf import PDFLiteratureParser
from backend.services.literature.parsers.text import TextLiteratureParser

__all__ = [
    "DOCXLiteratureParser",
    "LiteratureParser",
    "PDFLiteratureParser",
    "TextLiteratureParser",
    "parser_for_source",
]


def parser_for_source(
    source: SourceDocument,
    *,
    corpus_root: Path,
    quality_config: PageQualityConfig,
    ocr_adapter: OCRAdapter | None = None,
) -> LiteratureParser:
    if source.source_format == SourceFormat.PDF:
        return PDFLiteratureParser(
            corpus_root,
            quality_config=quality_config,
            ocr_adapter=ocr_adapter,
        )
    if source.source_format == SourceFormat.DOCX:
        return DOCXLiteratureParser(corpus_root, quality_config=quality_config)
    if source.source_format in {SourceFormat.TXT, SourceFormat.MARKDOWN}:
        return TextLiteratureParser(corpus_root, quality_config=quality_config)
    raise ValueError(f"No Literature V2 parser for {source.source_format.value}.")
