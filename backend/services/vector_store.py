"""Persistent ChromaDB adapter using provider-supplied embeddings."""

import importlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast

from backend.domain.documents import DocumentChunkPreview, DocumentMetadata
from backend.llm.base import EmbeddingClient

COLLECTION_NAMES = (
    "literature_chunks",
    "literature_chunks_real",
    "experiment_note_chunks",
    "safety_and_method_chunks",
)


@dataclass(frozen=True)
class RetrievedChunk:
    """One vector-search result with source provenance."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float
    relevance_score: float


class CollectionProtocol(Protocol):
    """Subset of the Chroma collection API used by the application."""

    def delete(self, *, where: dict[str, str]) -> None: ...

    def upsert(
        self,
        *,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, str | int | float | bool]],
    ) -> None: ...

    def query(
        self,
        *,
        query_embeddings: list[list[float]],
        n_results: int,
        include: list[str],
    ) -> dict[str, Any]: ...

    def count(self) -> int: ...


class ClientProtocol(Protocol):
    """Subset of the Chroma client API used by the application."""

    def get_or_create_collection(
        self,
        *,
        name: str,
        metadata: dict[str, str],
    ) -> CollectionProtocol: ...


class ChromaVectorStore:
    """Small typed boundary around persistent Chroma collections."""

    def __init__(self, persist_dir: Path, embedding_client: EmbeddingClient) -> None:
        persist_dir.mkdir(parents=True, exist_ok=True)
        chromadb_module = importlib.import_module("chromadb")
        self._client = cast(
            ClientProtocol,
            chromadb_module.PersistentClient(path=str(persist_dir)),
        )
        self._embedding_client = embedding_client
        fingerprint = getattr(embedding_client, "fingerprint", None)
        self._embedding_fingerprint = (
            str(fingerprint()) if callable(fingerprint) else embedding_client.__class__.__name__
        )

    def upsert_document(
        self,
        *,
        document_id: str,
        filename: str,
        metadata: DocumentMetadata,
        chunks: list[DocumentChunkPreview],
    ) -> None:
        """Replace all vectors for one document in its selected collection."""

        collection = self._collection(metadata.collection_name)
        collection.delete(where={"document_id": document_id})
        ids = [f"{document_id}:{chunk.chunk_index}" for chunk in chunks]
        documents = [chunk.text for chunk in chunks]
        metadatas = [
            _chunk_metadata(
                document_id=document_id,
                filename=filename,
                metadata=metadata,
                chunk=chunk,
            )
            for chunk in chunks
        ]
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=self._embedding_client.embed(documents),
            metadatas=metadatas,
        )

    def query(
        self,
        question: str,
        *,
        top_k: int,
        collections: tuple[str, ...] = COLLECTION_NAMES,
    ) -> list[RetrievedChunk]:
        """Search selected collections and globally rank their results."""

        query_embedding = self._embedding_client.embed([question])[0]
        retrieved: list[RetrievedChunk] = []
        for collection_name in collections:
            collection = self._collection(collection_name)
            count = collection.count()
            if count == 0:
                continue
            result = collection.query(
                query_embeddings=[query_embedding],
                n_results=min(top_k, count),
                include=["documents", "metadatas", "distances"],
            )
            ids = result["ids"][0]
            documents = (result["documents"] or [[]])[0]
            metadatas = (result["metadatas"] or [[]])[0]
            distances = (result["distances"] or [[]])[0]
            for chunk_id, text, metadata, distance in zip(
                ids,
                documents,
                metadatas,
                distances,
                strict=True,
            ):
                if text is None or metadata is None:
                    continue
                numeric_distance = float(distance)
                retrieved.append(
                    RetrievedChunk(
                        chunk_id=chunk_id,
                        text=text,
                        metadata=dict(metadata),
                        distance=numeric_distance,
                        relevance_score=max(-1.0, min(1.0, 1 - numeric_distance)),
                    )
                )
        return sorted(retrieved, key=lambda item: item.distance)[:top_k]

    def count(self, collection_name: str) -> int:
        """Return the number of indexed chunks in a collection."""

        return self._collection(collection_name).count()

    def _collection(self, name: str) -> CollectionProtocol:
        if name not in COLLECTION_NAMES:
            raise ValueError(f"Unsupported vector collection '{name}'.")
        return self._client.get_or_create_collection(
            name=name,
            metadata={
                "hnsw:space": "cosine",
                "embedding_fingerprint": self._embedding_fingerprint,
            },
        )


def _chunk_metadata(
    *,
    document_id: str,
    filename: str,
    metadata: DocumentMetadata,
    chunk: DocumentChunkPreview,
) -> dict[str, str | int | float | bool]:
    values: dict[str, str | int | float | bool] = {
        "document_id": document_id,
        "title": metadata.title,
        "filename": filename,
        "document_type": metadata.document_type,
        "collection_name": metadata.collection_name,
        "corpus_source": metadata.corpus_source,
        "chunk_index": chunk.chunk_index,
        "property_tags": ",".join(metadata.property_tags),
    }
    if chunk.page_number is not None:
        values["page_number"] = chunk.page_number
    if chunk.section:
        values["section"] = chunk.section
    if metadata.publication_year is not None:
        values["publication_year"] = metadata.publication_year
    if metadata.formulation_family:
        values["formulation_family"] = metadata.formulation_family
    if metadata.substrate:
        values["substrate"] = metadata.substrate
    return values
