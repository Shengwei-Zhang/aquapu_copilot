"""Offline document ingestion and grounded-answer integration tests."""

from pathlib import Path

from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.assistant import AssistantQueryRequest
from backend.domain.documents import DocumentMetadata
from backend.domain.enums import QueryRoute
from backend.llm.mock_client import MockLLMClient
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.query_router import route_query
from backend.services.rag_service import answer_query
from backend.services.vector_store import ChromaVectorStore


def test_offline_rag_ingests_retrieves_and_cites(
    db_session: Session,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())
    document_repository = DocumentRepository(db_session)
    ingest_knowledge_document(
        content=(
            b"# Water Resistance\n"
            b"Hydrophilic ionic groups may increase water uptake. "
            b"Matched wet-peel experiments are required."
        ),
        filename="water.md",
        metadata=DocumentMetadata(title="Water Resistance Note"),
        repository=document_repository,
        vector_store=store,
        settings=settings,
    )

    answer = answer_query(
        AssistantQueryRequest(
            question="Why can ionic groups affect water resistance?",
        ),
        experiment_repository=ExperimentRepository(db_session),
        vector_store=store,
    )

    assert document_repository.list().total == 1
    assert answer.route == QueryRoute.LITERATURE_RAG
    assert answer.insufficient_evidence is False
    assert answer.literature_evidence
    assert answer.sources[0].source_id.startswith("DOC-")
    assert answer.sources[0].quote


def test_structured_and_out_of_scope_routes(
    db_session: Session,
    tmp_path: Path,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=12))
    store = ChromaVectorStore(tmp_path / "chroma", MockLLMClient())
    repository = ExperimentRepository(db_session)

    structured = answer_query(
        AssistantQueryRequest(question="Which experiment has the highest wet peel?"),
        experiment_repository=repository,
        vector_store=store,
    )
    out_of_scope = answer_query(
        AssistantQueryRequest(question="What is today's weather?"),
        experiment_repository=repository,
        vector_store=store,
    )

    assert route_query("Explain EXP-001 using literature") == QueryRoute.MIXED_ANALYSIS
    assert structured.route == QueryRoute.STRUCTURED_DATA
    assert structured.experiment_evidence
    assert out_of_scope.route == QueryRoute.OUT_OF_SCOPE
    assert out_of_scope.insufficient_evidence is True
