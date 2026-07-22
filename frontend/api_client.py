"""Typed HTTP client for the AquaPU backend."""

import json
from typing import Any

import httpx


def get_health(base_url: str, timeout_seconds: float = 3.0) -> dict[str, Any]:
    """Fetch backend health information or raise an HTTP client error."""

    response = httpx.get(
        f"{base_url.rstrip('/')}/api/v1/health",
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return response.json()


def get_experiment_filter_options(base_url: str) -> dict[str, Any]:
    """Fetch available categorical filters and observed numeric ranges."""

    return _get_json(base_url, "/api/v1/experiments/options")


def search_experiments(
    base_url: str,
    parameters: dict[str, str | int | float | None],
) -> dict[str, Any]:
    """Fetch filtered experiment summaries."""

    return _get_json(
        base_url,
        "/api/v1/experiments",
        parameters={key: value for key, value in parameters.items() if value is not None},
    )


def get_experiment(base_url: str, experiment_id: str) -> dict[str, Any]:
    """Fetch one complete experiment record."""

    return _get_json(base_url, f"/api/v1/experiments/{experiment_id}")


def get_similar_experiments(
    base_url: str,
    experiment_id: str,
    *,
    limit: int = 5,
) -> dict[str, Any]:
    """Fetch nearest historical experiments."""

    return _get_json(
        base_url,
        f"/api/v1/experiments/{experiment_id}/similar",
        parameters={"limit": limit},
    )


def preview_knowledge_document(
    base_url: str,
    *,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    """Parse and chunk a knowledge document without persistence."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/documents/preview",
        files={"file": (filename, content)},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def ingest_knowledge_document(
    base_url: str,
    *,
    filename: str,
    content: bytes,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Confirm and index a reviewed knowledge document."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/documents/ingest",
        files={"file": (filename, content)},
        data={"metadata_json": json.dumps(metadata)},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def get_documents(base_url: str) -> dict[str, Any]:
    """Fetch indexed knowledge-document metadata."""

    return _get_json(base_url, "/api/v1/documents")


def preview_lab_report(
    base_url: str,
    *,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    """Extract reviewable fields from a laboratory report."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/report-extraction/preview",
        files={"file": (filename, content)},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()


def confirm_lab_report(
    base_url: str,
    *,
    filename: str,
    fields: list[dict[str, Any]],
) -> dict[str, Any]:
    """Persist explicitly reviewed report fields."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/report-extraction/confirm",
        json={"filename": filename, "fields": fields},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def query_assistant(
    base_url: str,
    *,
    question: str,
    route: str | None = None,
    corpus_source: str = "all",
) -> dict[str, Any]:
    """Ask the evidence-grounded R&D assistant."""

    payload: dict[str, Any] = {
        "question": question,
        "corpus_source": corpus_source,
    }
    if route:
        payload["route"] = route
    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/assistant/query",
        json=payload,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def preview_experiment_import(
    base_url: str,
    *,
    filename: str,
    content: bytes,
    column_mapping: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Upload a table for non-persistent mapping and validation."""

    return _post_experiment_file(
        base_url,
        path="/api/v1/experiments/import/preview",
        filename=filename,
        content=content,
        column_mapping=column_mapping or {},
    )


def confirm_experiment_import(
    base_url: str,
    *,
    filename: str,
    content: bytes,
    column_mapping: dict[str, str],
) -> dict[str, Any]:
    """Confirm a reviewed table for persistence."""

    return _post_experiment_file(
        base_url,
        path="/api/v1/experiments/import",
        filename=filename,
        content=content,
        column_mapping=column_mapping,
    )


def _post_experiment_file(
    base_url: str,
    *,
    path: str,
    filename: str,
    content: bytes,
    column_mapping: dict[str, str],
) -> dict[str, Any]:
    response = httpx.post(
        f"{base_url.rstrip('/')}{path}",
        files={"file": (filename, content)},
        data={"column_mapping": json.dumps(column_mapping)},
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def get_property_analytics(
    base_url: str,
    *,
    target: str,
    group_by: str,
) -> dict[str, Any]:
    """Fetch descriptive property analysis and Spearman correlations."""

    return _get_json(
        base_url,
        f"/api/v1/analytics/properties/{target}",
        parameters={"group_by": group_by},
    )


def train_property_model(
    base_url: str,
    *,
    target: str,
    model_scope: str,
) -> dict[str, Any]:
    """Train, compare, and persist exploratory baseline models."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/models/train",
        json={"target": target, "model_scope": model_scope},
        timeout=120.0,
    )
    response.raise_for_status()
    return response.json()


def get_models(base_url: str) -> dict[str, Any]:
    """Fetch persisted exploratory model inventory."""

    return _get_json(base_url, "/api/v1/models")


def get_model_metrics(base_url: str, model_id: str) -> dict[str, Any]:
    """Fetch a complete persisted model card."""

    return _get_json(base_url, f"/api/v1/models/{model_id}/metrics")


def generate_recommendations(
    base_url: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Generate bounded next-experiment hypotheses."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/recommendations/generate",
        json=request,
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def generate_report(
    base_url: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Generate and persist a traceable Markdown report."""

    response = httpx.post(
        f"{base_url.rstrip('/')}/api/v1/reports/generate",
        json=request,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def get_reports(base_url: str) -> dict[str, Any]:
    """Fetch generated report inventory."""

    return _get_json(base_url, "/api/v1/reports")


def get_report(base_url: str, report_id: str) -> dict[str, Any]:
    """Fetch one persisted Markdown report."""

    return _get_json(base_url, f"/api/v1/reports/{report_id}")


def _get_json(
    base_url: str,
    path: str,
    *,
    parameters: dict[str, str | int | float] | None = None,
) -> dict[str, Any]:
    response = httpx.get(
        f"{base_url.rstrip('/')}{path}",
        params=parameters,
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()
