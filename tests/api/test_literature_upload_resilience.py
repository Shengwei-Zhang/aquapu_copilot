"""Deployment resilience for production literature uploads."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.api.dependencies import get_vector_store
from backend.api.routers import literature as literature_router
from backend.core.config import Settings
from backend.core.database import get_session
from backend.main import create_app


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        literature_v2_corpus_root=tmp_path / "corpus",
        literature_v2_parsed_root=tmp_path / "parsed",
        literature_job_root=tmp_path / "jobs",
        literature_upload_root=tmp_path / "corpus" / "uploads",
        upload_dir=tmp_path / "knowledge-uploads",
        chroma_persist_dir=tmp_path / "chroma",
    )


def _client(
    *,
    db_session: Session,
    vector_store: object,
) -> TestClient:
    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_vector_store] = lambda: vector_store
    return TestClient(app)


def test_optional_rag_failure_preserves_successful_native_text_preflight(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(literature_router, "get_settings", lambda: settings)

    def reject_rag_write(**_kwargs: object) -> None:
        raise PermissionError("host bind mount is not writable")

    monkeypatch.setattr(literature_router, "ingest_knowledge_document", reject_rag_write)
    content = (
        "Waterborne polyurethane sample A was synthesized from polyol and diisocyanate. " * 20
    ).encode()

    with _client(db_session=db_session, vector_store=object()) as client:
        response = client.post(
            "/api/v1/literature/jobs",
            files={"file": ("article.txt", content, "text/plain")},
            data={
                "title": "Upload resilience",
                "document_type": "journal_article",
                "language": "en",
                "rights_confirmed": "true",
                "index_for_rag": "true",
            },
        )

    assert response.status_code == 201
    payload = response.json()
    assert payload["status"] == "ready"
    assert payload["native_text"] is True
    assert payload["rag_indexed"] is False
    assert any("RAG indexing was deferred" in warning for warning in payload["warnings"])
    assert Path(payload["source_path"]).is_file()


def test_unwritable_literature_storage_returns_actionable_507(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    monkeypatch.setattr(literature_router, "get_settings", lambda: settings)

    class FailingService:
        def __init__(self, _settings: Settings) -> None:
            pass

        def create(self, **_kwargs: object) -> None:
            raise PermissionError("read-only bind mount")

    monkeypatch.setattr(literature_router, "LiteratureProductionJobService", FailingService)

    with _client(db_session=db_session, vector_store=object()) as client:
        response = client.post(
            "/api/v1/literature/jobs",
            files={"file": ("article.txt", b"native text", "text/plain")},
            data={
                "title": "Unwritable upload",
                "document_type": "journal_article",
                "language": "en",
                "rights_confirmed": "true",
                "index_for_rag": "true",
            },
        )

    assert response.status_code == 507
    assert "cannot write" in response.json()["detail"]
    assert "mounted data directory" in response.json()["detail"]
