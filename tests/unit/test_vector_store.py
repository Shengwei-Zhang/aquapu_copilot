"""Persistent mock-embedding vector retrieval tests."""

from pathlib import Path

import pytest

from backend.domain.documents import DocumentChunkPreview, DocumentMetadata
from backend.llm.mock_client import MockLLMClient
from backend.services.vector_store import (
    VECTOR_INDEX_CONTRACT_VERSION,
    ChromaVectorStore,
    VectorDocumentInput,
    VectorIndexCompatibilityError,
)


class _FixedEmbedding:
    def __init__(self, dimension: int, name: str) -> None:
        self.dimension = dimension
        self.name = name

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vector = [0.0] * self.dimension
            vector[len(text) % self.dimension] = 1.0
            vectors.append(vector)
        return vectors

    def fingerprint(self) -> str:
        return self.name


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


def test_vector_store_reports_dimension_mismatch_before_raw_chroma_500(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    original = ChromaVectorStore(persist_dir, _FixedEmbedding(8, "model-8"))
    original.upsert_document(
        document_id="DOC-OLD",
        filename="old.md",
        metadata=DocumentMetadata(title="Old index"),
        chunks=[
            DocumentChunkPreview(
                chunk_index=0,
                token_count=2,
                text="old vector",
            )
        ],
    )

    incompatible = ChromaVectorStore(persist_dir, _FixedEmbedding(4, "model-4"))

    with pytest.raises(VectorIndexCompatibilityError) as caught:
        incompatible.query("old", top_k=1, collections=("literature_chunks",))

    assert caught.value.collection_name == "literature_chunks"
    assert caught.value.actual_dimension == 8
    assert caught.value.expected_dimension == 4


def test_vector_store_atomically_rebuilds_collection_for_new_dimension(
    tmp_path: Path,
) -> None:
    persist_dir = tmp_path / "chroma"
    old_store = ChromaVectorStore(persist_dir, _FixedEmbedding(8, "model-8"))
    metadata = DocumentMetadata(title="Rebuilt index")
    chunks = (
        DocumentChunkPreview(
            chunk_index=0,
            token_count=2,
            text="new vector",
        ),
    )
    old_store.upsert_document(
        document_id="DOC-REBUILD",
        filename="new.md",
        metadata=metadata,
        chunks=list(chunks),
    )

    new_store = ChromaVectorStore(persist_dir, _FixedEmbedding(4, "model-4"))
    rebuilt = new_store.replace_document_collection(
        "literature_chunks",
        [
            VectorDocumentInput(
                document_id="DOC-REBUILD",
                filename="new.md",
                metadata=metadata,
                chunks=chunks,
            )
        ],
    )

    compatibility = new_store.validate_collection_compatibility("literature_chunks")
    results = new_store.query("new", top_k=1, collections=("literature_chunks",))
    assert rebuilt.chunk_count == 1
    assert compatibility.compatible is True
    assert compatibility.recorded_dimension == 4
    assert compatibility.recorded_fingerprint == "model-4"
    assert compatibility.contract_version == VECTOR_INDEX_CONTRACT_VERSION
    assert results[0].metadata["document_id"] == "DOC-REBUILD"


def test_compatible_legacy_collection_can_receive_explicit_contract(
    tmp_path: Path,
) -> None:
    store = ChromaVectorStore(tmp_path / "chroma", _FixedEmbedding(4, "model-4"))
    store.upsert_document(
        document_id="DOC-CONTRACT",
        filename="contract.md",
        metadata=DocumentMetadata(title="Contract"),
        chunks=[
            DocumentChunkPreview(
                chunk_index=0,
                token_count=1,
                text="contract",
            )
        ],
    )

    compatibility = store.adopt_compatible_collection_contract("literature_chunks")

    assert compatibility.recorded_dimension == 4
    assert compatibility.recorded_fingerprint == "model-4"
    assert compatibility.contract_version == VECTOR_INDEX_CONTRACT_VERSION
