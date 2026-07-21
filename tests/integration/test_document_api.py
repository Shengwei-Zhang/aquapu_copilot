"""Knowledge-document and assistant API integration tests."""

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.api.dependencies import get_vector_store
from backend.api.routers import documents as documents_router
from backend.core.config import Settings
from backend.core.database import get_session
from backend.llm.mock_client import MockLLMClient
from backend.main import create_app
from backend.services.vector_store import ChromaVectorStore


def test_document_preview_ingest_and_assistant_query(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        _env_file=None,
        upload_dir=tmp_path / "uploads",
        chroma_persist_dir=tmp_path / "chroma",
    )
    store = ChromaVectorStore(settings.chroma_persist_dir, MockLLMClient())
    monkeypatch.setattr(documents_router, "get_settings", lambda: settings)

    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_vector_store] = lambda: store
    content = (
        b"# Wet Performance\nWater resistance should be checked with controlled wet peel tests."
    )
    metadata = {
        "title": "Wet Performance Note",
        "document_type": "technical_note",
        "collection_name": "literature_chunks",
        "publication_year": 2025,
    }
    with TestClient(app) as client:
        preview = client.post(
            "/api/v1/documents/preview",
            files={"file": ("wet.md", content, "text/markdown")},
        )
        ingest = client.post(
            "/api/v1/documents/ingest",
            files={"file": ("wet.md", content, "text/markdown")},
            data={"metadata_json": json.dumps(metadata)},
        )
        documents = client.get("/api/v1/documents")
        answer = client.post(
            "/api/v1/assistant/query",
            json={"question": "What evidence covers water resistance and wet peel?"},
        )

    assert preview.status_code == 200
    assert preview.json()["chunk_count"] == 1
    assert ingest.status_code == 200
    assert documents.json()["total"] == 1
    assert answer.status_code == 200
    assert answer.json()["sources"]
