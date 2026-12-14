"""Public Literature V2 API route contract tests."""

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from backend.api.dependencies import ensure_writes_allowed, get_vector_store
from backend.api.routers import literature as literature_router
from backend.core.config import Settings
from backend.core.database import get_session
from backend.domain.literature_jobs import LiteratureJobStatus
from backend.domain.literature_v2 import DocumentLanguage, DocumentType
from backend.main import create_app
from backend.services.literature.production_jobs import LiteratureProductionJobService


def test_literature_routes_are_exposed() -> None:
    with TestClient(create_app()) as client:
        schema = client.get("/openapi.json").json()

    paths = schema["paths"]
    assert "/api/v1/literature/jobs" in paths
    assert "delete" in paths["/api/v1/literature/jobs/{job_id}"]
    assert "/api/v1/literature/jobs/{job_id}/budget-estimate" in paths
    assert "post" in paths["/api/v1/literature/jobs/{job_id}/budget-estimate"]
    assert "/api/v1/literature/jobs/{job_id}/start" in paths
    assert "/api/v1/literature/batches" in paths
    assert "/api/v1/literature/batches/{batch_id}/start" in paths
    assert "/api/v1/literature/catalog" in paths
    assert "/api/v1/literature/facts" in paths
    assert "/api/v1/literature/jobs/{job_id}/review/preflight" in paths
    assert "/api/v1/literature/jobs/{job_id}/review/import" in paths
    assert "/api/v1/literature/jobs/{job_id}/review/ai-final" in paths
    assert "/api/v1/literature/jobs/{job_id}/release" in paths
    assert "/api/v1/literature/releases" in paths
    assert "/api/v1/literature/formal-samples" in paths
    assert "/api/v1/literature/formal-samples/{sample_id}" in paths
    assert "/api/v1/literature/search" in paths


def test_delete_literature_job_endpoint_allows_fresh_reupload(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    settings = Settings(
        _env_file=None,
        literature_v2_corpus_root=tmp_path / "corpus",
        literature_v2_parsed_root=tmp_path / "parsed",
        literature_v2_stage2_root=tmp_path / "stage2",
        literature_v2_stage3a_root=tmp_path / "stage3a",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_stage4a2_root=tmp_path / "stage4a2",
        literature_v2_stage4b_root=tmp_path / "stage4b",
        literature_release_root=tmp_path / "releases",
        literature_job_root=tmp_path / "jobs",
        literature_upload_root=tmp_path / "corpus" / "uploads",
        literature_v2_reports_root=tmp_path / "reports",
        literature_v2_dry_run_reports_root=tmp_path / "dry-run",
    )
    service = LiteratureProductionJobService(settings)
    content = ("Endpoint deletion source evidence. " * 80).encode()
    created = service.create(
        content=content,
        filename="endpoint-delete.txt",
        title="Endpoint deletion",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    service.store.update(created.job_id, status=LiteratureJobStatus.FAILED)
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    class EmptyVectorStore:
        def delete_document(self, *, collection_name: str, document_id: str) -> None:
            return None

    def session_override() -> Any:
        with Session(engine) as session:
            yield session

    app = create_app()
    app.dependency_overrides[get_session] = session_override
    app.dependency_overrides[get_vector_store] = EmptyVectorStore
    app.dependency_overrides[ensure_writes_allowed] = lambda: None
    monkeypatch.setattr(literature_router, "get_settings", lambda: settings)
    with TestClient(app) as client:
        response = client.delete(f"/api/v1/literature/jobs/{created.job_id}")

    assert response.status_code == 200
    assert response.json()["deleted_job_ids"] == [created.job_id]
    recreated = service.create(
        content=content,
        filename="endpoint-delete.txt",
        title="Fresh endpoint task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    assert recreated.job_id != created.job_id
    assert recreated.registration_disposition == "new"
