"""Persistent mock-embedding vector retrieval tests."""

from pathlib import Path

from backend.domain.documents import DocumentChunkPreview, DocumentMetadata
from backend.llm.mock_client import MockLLMClient
from backend.services.vector_store import ChromaVectorStore


def test_vector_store_retrieves_lexically_grounded_chunk(tmp_path: Path) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", MockLLMClient())
    store.upsert_document(
        document_id="DOC-WATER",
        filename="water.md",
        metadata=DocumentMetadata(
            title="Water Resistance",
            property_tags=["water resistance", "wet peel"],
        ),
        chunks=[
            DocumentChunkPreview(
                chunk_index=0,
                token_count=12,
                text="Hydrophilic ionic groups may increase water uptake and reduce resistance.",
            ),
            DocumentChunkPreview(
                chunk_index=1,
                token_count=10,
                text="Viscosity should be measured at controlled temperature.",
            ),
        ],
    )

    results = store.query("How can ionic groups affect water resistance?", top_k=2)

    assert results
    assert results[0].metadata["document_id"] == "DOC-WATER"
    assert "water" in results[0].text.lower()
