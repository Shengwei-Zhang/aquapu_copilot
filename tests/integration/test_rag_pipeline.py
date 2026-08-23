"""Offline document ingestion and grounded-answer integration tests."""

import json
from datetime import UTC, datetime
from pathlib import Path

from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.assistant import AssistantQueryRequest
from backend.domain.documents import DocumentMetadata
from backend.domain.enums import QueryRoute
from backend.domain.models import (
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureRelease,
)
from backend.llm.mock_client import MockLLMClient
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.query_router import route_query
from backend.services.rag_service import answer_query
from backend.services.vector_store import ChromaVectorStore


class RejectingVectorStore:
    """Fail when an exact formal Sample query broadens into global retrieval."""

    def query(
        self,
        question: str,
        *,
        top_k: int,
        collections: tuple[str, ...] | None = None,
    ) -> list[object]:
        del question, top_k, collections
        raise AssertionError("exact formal Sample unexpectedly queried the vector index")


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


def test_generic_knowledge_upload_reuses_existing_literature_content_identity(
    db_session: Session,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma-dedup-existing",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())
    repository = DocumentRepository(db_session)
    content = b"# Reviewed source\nThe same source bytes must have one identity."

    canonical = ingest_knowledge_document(
        content=content,
        filename="source.md",
        metadata=DocumentMetadata(
            title="Reviewed source",
            document_type="journal_article",
            collection_name="literature_chunks_real",
            corpus_source="real",
        ),
        repository=repository,
        vector_store=store,
        settings=settings,
        document_id_override="LIT-CANONICAL",
    )
    duplicate = ingest_knowledge_document(
        content=content,
        filename="source.md",
        metadata=DocumentMetadata(title="Duplicate knowledge upload"),
        repository=repository,
        vector_store=store,
        settings=settings,
    )

    assert canonical.document.document_id == "LIT-CANONICAL"
    assert duplicate.document.document_id == "LIT-CANONICAL"
    assert duplicate.replaced_existing is True
    assert "duplicate upload was not added" in duplicate.message
    assert repository.list().total == 1
    assert len(repository.list_all()) == 1
    assert store.count("literature_chunks") == 0
    assert store.count("literature_chunks_real") == 1


def test_literature_identity_supersedes_earlier_generic_upload_after_safe_indexing(
    db_session: Session,
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma-dedup-promote",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())
    repository = DocumentRepository(db_session)
    content = b"# Source\nPromote a generic upload to its corpus identity."

    generic = ingest_knowledge_document(
        content=content,
        filename="source.md",
        metadata=DocumentMetadata(title="Generic source"),
        repository=repository,
        vector_store=store,
        settings=settings,
    )
    canonical = ingest_knowledge_document(
        content=content,
        filename="source.md",
        metadata=DocumentMetadata(
            title="Canonical source",
            document_type="journal_article",
            collection_name="literature_chunks_real",
            corpus_source="real",
        ),
        repository=repository,
        vector_store=store,
        settings=settings,
        document_id_override="LIT-CANONICAL",
    )

    assert generic.document.document_id.startswith("DOC-")
    assert canonical.document.document_id == "LIT-CANONICAL"
    assert canonical.replaced_existing is True
    assert repository.get(generic.document.document_id) is None
    assert repository.list().total == 1
    assert store.count("literature_chunks") == 0
    assert store.count("literature_chunks_real") == 1


def test_real_corpus_disclaimer_does_not_call_reviewed_evidence_synthetic(
    db_session: Session,
    tmp_path: Path,
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma-real", MockLLMClient())
    store.upsert_formal_entities(
        document_id="LIT-REAL-1",
        release_id="LREL-1",
        entities=[
            {
                "entity_type": "formulation_fact",
                "entity_id": "FACT-1",
                "searchable_text": "polyurethane formulation polyol isocyanate",
                "evidence_ids": ["EVD-1"],
                "source_quote": "A polyurethane formulation used a polyol and isocyanate.",
                "title": "Reviewed article",
                "document_type": "journal_article",
            }
        ],
    )

    answer = answer_query(
        AssistantQueryRequest(
            question="What evidence is available about polyurethane formulations?",
            route=QueryRoute.LITERATURE_RAG,
            corpus_source="real",
        ),
        experiment_repository=ExperimentRepository(db_session),
        vector_store=store,
    )

    assert answer.insufficient_evidence is False
    assert "reviewed formal releases" in answer.conflicting_or_missing_evidence
    assert "synthetic" not in answer.conflicting_or_missing_evidence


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


def test_real_structured_route_uses_formal_release_entities(
    db_session: Session,
    tmp_path: Path,
) -> None:
    release = LiteratureRelease(
        release_id="LREL-FORMAL-1",
        document_id="LIT-FORMAL-1",
        source_sha256="a" * 64,
        package_sha256="b" * 64,
        review_revision_id="review-r1",
        review_artifact_path="review.json",
        reviewer="reviewer",
        status="released",
        entity_count=11,
        evidence_count=1,
        manifest_json='{"review_authority":"human_roundtrip"}',
        created_at=datetime.now(UTC),
    )
    sequence_by_suffix = [7, 2, 10, 1, 8, 3, 9, 4, 6, 5]
    entities = [
        LiteratureEntityRecord(
            release_id=release.release_id,
            document_id=release.document_id,
            entity_type="sample",
            entity_id="SMP-FORMAL-1",
            sample_id="SMP-FORMAL-1",
            evidence_ids_json='["EVD-FORMAL-1"]',
            searchable_text="WBPU/MLA-4",
            payload_json=json.dumps({"sample_code": "WBPU/MLA-4"}),
        ),
        *[
            LiteratureEntityRecord(
                release_id=release.release_id,
                document_id=release.document_id,
                entity_type="procedure_step",
                entity_id=f"STEP-FORMAL-{suffix:02d}",
                sample_id="SMP-FORMAL-1",
                evidence_ids_json='["EVD-FORMAL-1"]',
                searchable_text=f"procedure action {sequence}",
                payload_json=json.dumps(
                    {
                        "sample_id": "SMP-FORMAL-1",
                        "sequence": sequence,
                        "action": f"Perform procedure action {sequence}.",
                    }
                ),
            )
            for suffix, sequence in enumerate(sequence_by_suffix, start=1)
        ],
    ]
    evidence = [
        LiteratureEvidenceRecord(
            release_id=release.release_id,
            document_id=release.document_id,
            evidence_id="EVD-FORMAL-1",
            page_number=4,
            source_quote="The prepolymer was dispersed in water to prepare WBPU/MLA-4.",
            locator_json='{"locator_type":"page"}',
        )
    ]
    formal_repository = LiteratureReleaseRepository(db_session)
    formal_repository.replace_release(release, entities, evidence)
    answer = answer_query(
        AssistantQueryRequest(
            question="How was WBPU/MLA-4 synthesized?",
            route=QueryRoute.MIXED_ANALYSIS,
            corpus_source="real",
        ),
        experiment_repository=ExperimentRepository(db_session),
        formal_release_repository=formal_repository,
        vector_store=RejectingVectorStore(),  # type: ignore[arg-type]
    )

    assert answer.insufficient_evidence is False
    assert len(answer.experiment_evidence) == 11
    procedure_lines = [
        item for item in answer.experiment_evidence if item.startswith("**Procedure step")
    ]
    assert [
        int(item.split("**", 2)[1].removeprefix("Procedure step "))
        for item in procedure_lines
    ] == list(range(1, 11))
    assert answer.experiment_evidence[0].startswith("**Sample**")
    assert answer.literature_evidence == []
    assert {source.source_type for source in answer.sources} == {
        "formal_release_entity"
    }
    assert answer.sources[0].source_id == "LIT-FORMAL-1"
    assert "gpt56_reviewed_literature" not in answer.rendered_markdown
