"""Index GPT-5.6-reviewed real literature into an isolated RAG collection."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_engine, init_db
from backend.domain.documents import DocumentMetadata
from backend.domain.extraction_schemas import ExtractedField, LiteratureMetadataExtraction
from backend.llm import create_llm_client
from backend.repositories.document_repository import DocumentRepository
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.vector_store import ChromaVectorStore

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BATCH = PROJECT_ROOT / "data/evaluation/heterogeneous_pilot_batch_1.csv"


def main() -> int:
    settings = get_settings()
    init_db()
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir,
        create_llm_client(settings),
    )
    rows = list(csv.DictReader(DEFAULT_BATCH.open(encoding="utf-8")))
    indexed = 0
    with Session(get_engine()) as session:
        repository = DocumentRepository(session)
        for row in rows:
            document_id = row["document_id"]
            pdf_path = settings.project_root / "data/real_data/literature" / row["filename"]
            metadata_path = (
                settings.project_root
                / "data/review/heterogeneous_batch_1"
                / document_id
                / "gpt56/reviewed_metadata.json"
            )
            reviewed = LiteratureMetadataExtraction.model_validate_json(
                metadata_path.read_text(encoding="utf-8")
            )
            ingest_knowledge_document(
                content=pdf_path.read_bytes(),
                filename=pdf_path.name,
                metadata=DocumentMetadata(
                    title=_text(reviewed.title) or pdf_path.stem,
                    document_type=_text(reviewed.document_type) or row["document_type"],
                    collection_name="literature_chunks_real",
                    publication_year=_year(reviewed.year),
                    formulation_family=_text(reviewed.polymer_system),
                    substrate=_text(reviewed.substrate_types),
                    property_tags=_tags(reviewed.target_properties),
                    corpus_source="real",
                ),
                repository=repository,
                vector_store=vector_store,
                settings=settings,
                document_id_override=document_id,
            )
            indexed += 1
    print(f"Indexed {indexed} GPT-5.6-reviewed real literature documents.")
    return 0


def _value(field: ExtractedField) -> Any:
    return field.normalized_value if field.normalized_value is not None else field.raw_value


def _text(field: ExtractedField) -> str | None:
    value = _value(field)
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return None


def _year(field: ExtractedField) -> int | None:
    value = _value(field)
    if isinstance(value, int | float):
        return int(value)
    if isinstance(value, str) and value.isdigit():
        return int(value)
    return None


def _tags(field: ExtractedField) -> list[str]:
    value = _value(field)
    if isinstance(value, list):
        return [str(item)[:100] for item in value[:20]]
    if isinstance(value, str):
        return [value[:100]]
    return []


if __name__ == "__main__":
    raise SystemExit(main())
