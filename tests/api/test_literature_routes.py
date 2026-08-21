"""Public Literature V2 API route contract tests."""

from fastapi.testclient import TestClient

from backend.main import create_app


def test_literature_routes_are_exposed() -> None:
    with TestClient(create_app()) as client:
        schema = client.get("/openapi.json").json()

    paths = schema["paths"]
    assert "/api/v1/literature/jobs" in paths
    assert "/api/v1/literature/jobs/{job_id}/budget-estimate" in paths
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
