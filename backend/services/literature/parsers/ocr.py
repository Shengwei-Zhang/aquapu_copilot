"""Optional OCR contract; Phase 1A intentionally ships no OCR engine."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, Field


class OCRPageResult(BaseModel):
    text: str
    confidence: float | None = Field(default=None, ge=0, le=1)
    adapter_name: str
    adapter_version: str
    warnings: list[str] = Field(default_factory=list)


class OCRAdapter(Protocol):
    adapter_name: str
    adapter_version: str

    @property
    def available(self) -> bool: ...

    def recognize_page(
        self,
        source_path: Path,
        *,
        page_index: int,
    ) -> OCRPageResult: ...


class UnavailableOCRAdapter:
    """Explicitly unavailable adapter that never fabricates OCR output."""

    adapter_name = "unavailable"
    adapter_version = "ocr-unavailable-v1"

    @property
    def available(self) -> bool:
        return False

    def recognize_page(
        self,
        source_path: Path,
        *,
        page_index: int,
    ) -> OCRPageResult:
        del source_path, page_index
        raise RuntimeError("OCR is unavailable in Literature V2 Phase 1A.")
