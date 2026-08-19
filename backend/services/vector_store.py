"""Persistent ChromaDB adapter using provider-supplied embeddings."""

import importlib
import re
from collections.abc import Sequence
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, cast
from uuid import uuid4

from backend.domain.documents import DocumentChunkPreview, DocumentMetadata
from backend.llm.base import EmbeddingClient

COLLECTION_NAMES = (
    "literature_chunks",
    "literature_chunks_real",
    "experiment_note_chunks",
    "safety_and_method_chunks",
    "literature_formal_entities",
)
VECTOR_INDEX_CONTRACT_VERSION = "vector-index-v1"
_DIMENSION_ERROR = re.compile(
    r"expecting embedding with dimension of (?P<actual>\d+), got (?P<expected>\d+)",
    flags=re.IGNORECASE,
)


class VectorIndexCompatibilityError(RuntimeError):
    """The persisted collection cannot accept the configured embedding vectors."""

    def __init__(
        self,
        collection_name: str,
        *,
        expected_dimension: int,
        actual_dimension: int | None,
        detail: str,
    ) -> None:
        self.collection_name = collection_name
        self.expected_dimension = expected_dimension
        self.actual_dimension = actual_dimension
        actual = "unknown" if actual_dimension is None else str(actual_dimension)
        super().__init__(
            f"Vector collection '{collection_name}' is incompatible with the configured "
            f"embedding model (index dimension={actual}, runtime "
            f"dimension={expected_dimension}). {detail}"
        )


@dataclass(frozen=True)
class RetrievedChunk:
    """One vector-search result with source provenance."""

    chunk_id: str
    text: str
    metadata: dict[str, Any]
    distance: float
    relevance_score: float


@dataclass(frozen=True)
class VectorCollectionCompatibility:
    """Result of an executable embedding/index compatibility probe."""

    collection_name: str
    count: int
    compatible: bool
    expected_dimension: int
    recorded_dimension: int | None
    expected_fingerprint: str
    recorded_fingerprint: str | None
    contract_version: str | None


@dataclass(frozen=True)
class VectorDocumentInput:
    """One fully parsed document used for an atomic collection rebuild."""

    document_id: str
    filename: str
    metadata: DocumentMetadata
    chunks: tuple[DocumentChunkPreview, ...]


@dataclass(frozen=True)
class VectorCollectionRebuildResult:
    """Summary of an atomic collection replacement."""

    collection_name: str
    document_count: int
    chunk_count: int
    embedding_dimension: int
    embedding_fingerprint: str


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
        where: dict[str, Any] | None = None,
    ) -> dict[str, Any]: ...

    def count(self) -> int: ...

    @property
    def metadata(self) -> dict[str, Any] | None: ...

    def modify(
        self,
        name: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None: ...


class ClientProtocol(Protocol):
    """Subset of the Chroma client API used by the application."""

    def get_or_create_collection(
        self,
        *,
        name: str,
        metadata: dict[str, str | int | float | bool],
    ) -> CollectionProtocol: ...

    def delete_collection(self, name: str) -> None: ...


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
        probe = self._embedding_client.embed(["AquaPU embedding dimension probe"])
        if len(probe) != 1 or not probe[0]:
            raise ValueError("Embedding provider returned no vector for the dimension probe.")
        self._embedding_dimension = len(probe[0])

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
        self._validate_collection_with_embedding(
            metadata.collection_name,
            collection,
            self._embedding_client.embed(["AquaPU collection compatibility probe"])[0],
        )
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

    def delete_document(self, *, collection_name: str, document_id: str) -> None:
        """Remove every chunk belonging to one superseded document identity."""

        if collection_name not in COLLECTION_NAMES:
            raise ValueError(f"Unsupported vector collection '{collection_name}'.")
        self._collection(collection_name).delete(where={"document_id": document_id})

    def upsert_formal_entities(
        self,
        *,
        document_id: str,
        release_id: str,
        entities: list[dict[str, Any]],
        replaced_release_ids: tuple[str, ...] = (),
        review_authority: str = "human_roundtrip",
    ) -> int:
        """Replace one document's reviewed formal-entity vectors."""

        collection = self._collection("literature_formal_entities")
        self._validate_collection_with_embedding(
            "literature_formal_entities",
            collection,
            self._embedding_client.embed(["AquaPU collection compatibility probe"])[0],
        )
        if not entities:
            collection.delete(where={"release_id": release_id})
            for previous_release_id in replaced_release_ids:
                collection.delete(where={"release_id": previous_release_id})
            return 0
        ids = [f"{release_id}:{item['entity_type']}:{item['entity_id']}" for item in entities]
        documents = [str(item["searchable_text"]) for item in entities]
        metadatas: list[dict[str, str | int | float | bool]] = []
        for item in entities:
            metadata: dict[str, str | int | float | bool] = {
                "document_id": document_id,
                "release_id": release_id,
                "entity_id": str(item["entity_id"]),
                "entity_type": str(item["entity_type"]),
                "review_state": (
                    "formal_ai_final_delegated"
                    if review_authority == "ai_final_delegated"
                    else "formal_human_reviewed"
                ),
                "review_authority": review_authority,
                "evidence_ids": ",".join(str(value) for value in item.get("evidence_ids") or []),
            }
            for key in (
                "sample_id",
                "test_method_id",
                "canonical_field_code",
                "title",
                "document_type",
                "filename",
            ):
                value = item.get(key)
                if value:
                    metadata[key] = str(value)
            source_quote = item.get("source_quote")
            if source_quote:
                metadata["source_quote"] = str(source_quote)
            page_number = item.get("page_number")
            if isinstance(page_number, int):
                metadata["page_number"] = page_number
            metadatas.append(metadata)
        embeddings = self._embedding_client.embed(documents)
        # The same immutable package can be re-indexed when the index contract
        # evolves. Remove prior IDs first so obsolete identity schemes cannot
        # survive next to the corrected records.
        collection.delete(where={"release_id": release_id})
        collection.upsert(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        for previous_release_id in replaced_release_ids:
            if previous_release_id != release_id:
                collection.delete(where={"release_id": previous_release_id})
        return len(ids)

    def query(
        self,
        question: str,
        *,
        top_k: int,
        collections: tuple[str, ...] = COLLECTION_NAMES,
        metadata_filter: dict[str, str] | None = None,
    ) -> list[RetrievedChunk]:
        """Search selected collections and globally rank their results."""

        query_embedding = self._embedding_client.embed([question])[0]
        retrieved: list[RetrievedChunk] = []
        for collection_name in collections:
            collection = self._collection(collection_name)
            count = collection.count()
            if count == 0:
                continue
            query_arguments: dict[str, Any] = {
                "query_embeddings": [query_embedding],
                "n_results": min(top_k, count),
                "include": ["documents", "metadatas", "distances"],
            }
            if metadata_filter:
                filters = [{key: value} for key, value in sorted(metadata_filter.items())]
                query_arguments["where"] = (
                    filters[0] if len(filters) == 1 else {"$and": filters}
                )
            try:
                result = collection.query(
                    **query_arguments,
                )
            except Exception as exc:
                mismatch = _dimension_mismatch(exc)
                if mismatch is None:
                    raise
                actual_dimension, expected_dimension = mismatch
                raise VectorIndexCompatibilityError(
                    collection_name,
                    expected_dimension=expected_dimension,
                    actual_dimension=actual_dimension,
                    detail="Rebuild this collection with the active embedding provider.",
                ) from exc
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

    def delete_formal_release(self, release_id: str) -> None:
        """Remove vectors for one failed or superseded formal release."""

        self._collection("literature_formal_entities").delete(
            where={"release_id": release_id}
        )

    def count(self, collection_name: str) -> int:
        """Return the number of indexed chunks in a collection."""

        return self._collection(collection_name).count()

    @property
    def embedding_dimension(self) -> int:
        """Return the configured runtime embedding dimension."""

        return self._embedding_dimension

    @property
    def embedding_fingerprint(self) -> str:
        """Return the configured runtime embedding identity."""

        return self._embedding_fingerprint

    def validate_collection_compatibility(
        self,
        collection_name: str,
    ) -> VectorCollectionCompatibility:
        """Execute a read-only query probe against one persisted collection."""

        collection = self._collection(collection_name)
        probe = self._embedding_client.embed(["AquaPU collection compatibility probe"])[0]
        return self._validate_collection_with_embedding(
            collection_name,
            collection,
            probe,
        )

    def adopt_compatible_collection_contract(
        self,
        collection_name: str,
    ) -> VectorCollectionCompatibility:
        """Stamp the 384-dimensional contract only after an executable probe passes."""

        collection = self._collection(collection_name)
        probe = self._embedding_client.embed(["AquaPU collection compatibility probe"])[0]
        self._validate_collection_with_embedding(collection_name, collection, probe)
        # Chroma rejects hnsw:* keys in Collection.modify even when their value
        # is unchanged. The distance configuration remains attached to the
        # collection; this metadata records only the application-level contract.
        collection.modify(
            metadata={
                "embedding_fingerprint": self._embedding_fingerprint,
                "embedding_dimension": self._embedding_dimension,
                "vector_index_contract_version": VECTOR_INDEX_CONTRACT_VERSION,
            }
        )
        return self._validate_collection_with_embedding(
            collection_name,
            collection,
            probe,
        )

    def replace_document_collection(
        self,
        collection_name: str,
        documents: Sequence[VectorDocumentInput],
    ) -> VectorCollectionRebuildResult:
        """Build a replacement collection and swap it in only after validation."""

        if collection_name not in COLLECTION_NAMES:
            raise ValueError(f"Unsupported vector collection '{collection_name}'.")
        if collection_name == "literature_formal_entities":
            raise ValueError("Formal entity collections must be rebuilt from release artifacts.")
        document_ids = [document.document_id for document in documents]
        if len(document_ids) != len(set(document_ids)):
            raise ValueError("Document IDs must be unique during a collection rebuild.")
        for document in documents:
            if document.metadata.collection_name != collection_name:
                raise ValueError(
                    f"Document '{document.document_id}' belongs to "
                    f"'{document.metadata.collection_name}', not '{collection_name}'."
                )
            if not document.chunks:
                raise ValueError(
                    f"Document '{document.document_id}' has no chunks to rebuild."
                )

        suffix = uuid4().hex[:12]
        temporary_name = f"{collection_name}__rebuild__{suffix}"
        backup_name = f"{collection_name}__backup__{suffix}"
        temporary = self._client.get_or_create_collection(
            name=temporary_name,
            metadata=self._new_collection_metadata(),
        )
        expected_chunk_count = 0
        swapped_original = False
        original = self._collection(collection_name)
        try:
            for document in documents:
                ids = [
                    f"{document.document_id}:{chunk.chunk_index}"
                    for chunk in document.chunks
                ]
                texts = [chunk.text for chunk in document.chunks]
                temporary.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=self._embedding_client.embed(texts),
                    metadatas=[
                        _chunk_metadata(
                            document_id=document.document_id,
                            filename=document.filename,
                            metadata=document.metadata,
                            chunk=chunk,
                        )
                        for chunk in document.chunks
                    ],
                )
                expected_chunk_count += len(document.chunks)
            if temporary.count() != expected_chunk_count:
                raise RuntimeError(
                    "Temporary collection count does not match the rebuilt chunk count."
                )
            self._validate_collection_with_embedding(
                collection_name,
                temporary,
                self._embedding_client.embed(
                    ["AquaPU rebuilt collection validation probe"]
                )[0],
            )
            original.modify(name=backup_name)
            swapped_original = True
            temporary.modify(name=collection_name)
            self._client.delete_collection(backup_name)
        except Exception:
            if swapped_original:
                with suppress(Exception):
                    original.modify(name=collection_name)
            with suppress(Exception):
                self._client.delete_collection(temporary_name)
            raise
        return VectorCollectionRebuildResult(
            collection_name=collection_name,
            document_count=len(documents),
            chunk_count=expected_chunk_count,
            embedding_dimension=self._embedding_dimension,
            embedding_fingerprint=self._embedding_fingerprint,
        )

    def _collection(self, name: str) -> CollectionProtocol:
        if name not in COLLECTION_NAMES:
            raise ValueError(f"Unsupported vector collection '{name}'.")
        return self._client.get_or_create_collection(
            name=name,
            metadata=self._new_collection_metadata(),
        )

    def _new_collection_metadata(self) -> dict[str, str | int | float | bool]:
        return {
            "hnsw:space": "cosine",
            "embedding_fingerprint": self._embedding_fingerprint,
            "embedding_dimension": self._embedding_dimension,
            "vector_index_contract_version": VECTOR_INDEX_CONTRACT_VERSION,
        }

    def _validate_collection_with_embedding(
        self,
        collection_name: str,
        collection: CollectionProtocol,
        probe_embedding: list[float],
    ) -> VectorCollectionCompatibility:
        count = collection.count()
        metadata = dict(collection.metadata or {})
        recorded_dimension_value = metadata.get("embedding_dimension")
        recorded_dimension = (
            int(recorded_dimension_value)
            if isinstance(recorded_dimension_value, (int, float))
            else None
        )
        recorded_fingerprint_value = metadata.get("embedding_fingerprint")
        recorded_fingerprint = (
            str(recorded_fingerprint_value)
            if recorded_fingerprint_value is not None
            else None
        )
        contract_value = metadata.get("vector_index_contract_version")
        contract_version = str(contract_value) if contract_value is not None else None
        if count and recorded_dimension not in {None, self._embedding_dimension}:
            raise VectorIndexCompatibilityError(
                collection_name,
                expected_dimension=self._embedding_dimension,
                actual_dimension=recorded_dimension,
                detail="The stored vector-index contract has a different dimension.",
            )
        if count:
            try:
                collection.query(
                    query_embeddings=[probe_embedding],
                    n_results=1,
                    include=["distances"],
                )
            except Exception as exc:
                mismatch = _dimension_mismatch(exc)
                if mismatch is None:
                    raise
                actual_dimension, expected_dimension = mismatch
                raise VectorIndexCompatibilityError(
                    collection_name,
                    expected_dimension=expected_dimension,
                    actual_dimension=actual_dimension,
                    detail="The persisted vectors must be rebuilt before retrieval.",
                ) from exc
        return VectorCollectionCompatibility(
            collection_name=collection_name,
            count=count,
            compatible=True,
            expected_dimension=self._embedding_dimension,
            recorded_dimension=recorded_dimension,
            expected_fingerprint=self._embedding_fingerprint,
            recorded_fingerprint=recorded_fingerprint,
            contract_version=contract_version,
        )


def _dimension_mismatch(exc: Exception) -> tuple[int, int] | None:
    match = _DIMENSION_ERROR.search(str(exc))
    if match is None:
        return None
    return int(match.group("actual")), int(match.group("expected"))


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
