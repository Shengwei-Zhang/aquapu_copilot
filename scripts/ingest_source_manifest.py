"""Validate and ingest approved datasets and literature from a source manifest."""

import argparse
from pathlib import Path

from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_engine, init_db
from backend.domain.documents import DocumentMetadata
from backend.llm import create_llm_client
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.data_manifest import load_manifest, require_redistributable
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.experiment_import import commit_experiment_import
from backend.services.vector_store import ChromaVectorStore


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/source_manifest.json"),
    )
    parser.add_argument(
        "--public",
        action="store_true",
        help="Reject sources that cannot be publicly redistributed.",
    )
    args = parser.parse_args()
    manifest_path = args.manifest.resolve()
    manifest = load_manifest(manifest_path)
    settings = get_settings()
    engine = get_engine()
    init_db(engine)
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir,
        create_llm_client(settings),
    )

    with Session(engine) as session:
        experiments = ExperimentRepository(session)
        documents = DocumentRepository(session)
        for source in manifest.sources:
            if args.public:
                require_redistributable(source)
            path = (manifest_path.parent / source.local_path).resolve()
            if source.kind == "experiment_dataset":
                experiment_result = commit_experiment_import(
                    content=path.read_bytes(),
                    filename=path.name,
                    custom_mapping=source.field_mapping,
                    repository=experiments,
                    settings=settings,
                )
                print(
                    f"{source.source_id}: inserted={experiment_result.inserted}, "
                    f"skipped={experiment_result.skipped}"
                )
            else:
                document_result = ingest_knowledge_document(
                    content=path.read_bytes(),
                    filename=path.name,
                    metadata=DocumentMetadata(
                        title=source.title,
                        document_type="journal_article",
                        collection_name="literature_chunks",
                    ),
                    repository=documents,
                    vector_store=vector_store,
                    settings=settings,
                )
                print(f"{source.source_id}: chunks={document_result.document.chunk_count}")


if __name__ == "__main__":
    main()
