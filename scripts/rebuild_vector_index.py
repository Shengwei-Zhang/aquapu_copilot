"""Rebuild one knowledge-document Chroma collection from verified source files."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from sqlmodel import Session

from backend.api.dependencies import get_embedding_client
from backend.core.config import Settings
from backend.core.database import get_engine
from backend.repositories.document_repository import DocumentRepository
from backend.services.vector_index_maintenance import (
    rebuild_knowledge_document_collection,
)
from backend.services.vector_store import ChromaVectorStore


def build_parser() -> argparse.ArgumentParser:
    """Build the explicit, collection-scoped maintenance command."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--collection",
        required=True,
        choices=(
            "literature_chunks",
            "literature_chunks_real",
            "experiment_note_chunks",
            "safety_and_method_chunks",
        ),
    )
    parser.add_argument("--report", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Verify registered sources and atomically replace the selected collection."""

    args = build_parser().parse_args(argv)
    settings = Settings()
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir,
        get_embedding_client(),
    )
    with Session(get_engine()) as session:
        report = rebuild_knowledge_document_collection(
            collection_name=args.collection,
            repository=DocumentRepository(session),
            vector_store=vector_store,
            settings=settings,
        )
    payload = report.to_dict()
    rendered = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
