"""Index synthetic demonstration knowledge documents."""

from pathlib import Path

from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_engine, init_db
from backend.domain.documents import DocumentMetadata
from backend.llm import create_llm_client
from backend.repositories.document_repository import DocumentRepository
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.vector_store import ChromaVectorStore

KNOWLEDGE_DIRECTORY = Path("data/demo/knowledge_base")


def main() -> None:
    """Index all Markdown demonstration documents idempotently."""

    settings = get_settings()
    engine = get_engine()
    init_db(engine)
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir,
        create_llm_client(settings),
    )
    indexed = 0
    with Session(engine) as session:
        repository = DocumentRepository(session)
        for path in sorted(KNOWLEDGE_DIRECTORY.glob("*.md")):
            ingest_knowledge_document(
                content=path.read_bytes(),
                filename=path.name,
                metadata=DocumentMetadata(
                    title=path.stem.replace("_", " ").title(),
                    document_type="technical_note",
                    collection_name="literature_chunks",
                    publication_year=2025,
                    property_tags=_tags_for(path.stem),
                ),
                repository=repository,
                vector_store=vector_store,
                settings=settings,
            )
            indexed += 1
    print(f"Indexed {indexed} synthetic knowledge documents.")


def _tags_for(stem: str) -> list[str]:
    tags = stem.replace("_", " ").split()
    return tags[:5]


if __name__ == "__main__":
    main()
