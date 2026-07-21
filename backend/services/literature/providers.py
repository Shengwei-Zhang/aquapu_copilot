"""Provider contracts for the unified multimodal literature pipeline."""

from pathlib import Path
from typing import Protocol, TypeVar

from pydantic import BaseModel

from backend.domain.unified_extraction_schemas import (
    DocumentPackage,
    Figure,
    Table,
)
from backend.llm.routing.executor import RoutedExecutor
from backend.llm.routing.models import TaskContext
from backend.llm.routing.task_types import TaskType

T = TypeVar("T", bound=BaseModel)


class TextExtractionProvider(Protocol):
    model_name: str

    def extract(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        """Extract structured data from text-only context."""


class VisionProvider(Protocol):
    provider_name: str

    def analyze_page(
        self,
        *,
        document_id: str,
        pdf_page_index: int,
        image_path: Path,
        native_text: str,
    ) -> list[Figure]:
        """Convert a rendered page into text-bearing figure artifacts."""


class TableExtractionProvider(Protocol):
    provider_name: str

    def extract_tables(
        self,
        *,
        document_id: str,
        pdf_path: Path,
        pdf_page_index: int,
        printed_page_label: str | None,
    ) -> list[Table]:
        """Return tables reconstructed without a generative text model."""


class DocumentParserProvider(Protocol):
    provider_name: str

    def parse(
        self,
        *,
        document_id: str,
        pdf_path: Path,
        output_dir: Path,
    ) -> DocumentPackage:
        """Build one deterministic document package."""


class DeepSeekTextExtractionProvider:
    """Text-only DeepSeek adapter; images are never accepted here."""

    def __init__(self, executor: RoutedExecutor) -> None:
        self._executor = executor
        self.model_name = "scenario-routed"

    def extract(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> T:
        result = self._executor.execute(
            context=TaskContext(
                task_type=TaskType.SINGLE_TABLE_EXTRACTION,
                input_token_estimate=max(1, len(user_prompt) // 4),
            ),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            response_model=response_model,
            prompt_version="provider-adapter-v1",
            schema_version=response_model.__name__,
        )
        if result.parsed_result is None:
            raise RuntimeError(f"Route requires {result.validation_status}.")
        return result.parsed_result
