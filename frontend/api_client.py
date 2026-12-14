"""Typed HTTP client for the AquaPU backend."""

import json
import os
from typing import Any, Protocol, cast

import httpx

_DEFAULT_ASSISTANT_TIMEOUT_SECONDS = 420.0


class _ResponseProtocol(Protocol):
    content: bytes

    def raise_for_status(self) -> None: ...

    def json(self) -> dict[str, Any]: ...


def _post(*args: Any, **kwargs: Any) -> _ResponseProtocol:
    """POST with the optional private-deployment write credential."""

    token = os.getenv("AQUAPU_API_TOKEN", "").strip()
    if token:
        headers = dict(kwargs.pop("headers", {}) or {})
        headers["Authorization"] = f"Bearer {token}"
        kwargs["headers"] = headers
    return cast(_ResponseProtocol, httpx.post(*args, **kwargs))


def get_health(base_url: str, timeout_seconds: float = 3.0) -> dict[str, Any]:
    """Fetch backend health information or raise an HTTP client error."""

    response = httpx.get(
        f"{base_url.rstrip('/')}/api/v1/health",
        timeout=timeout_seconds,
    )
    response.raise_for_status()
    return cast(dict[str, Any], response.json())


def get_experiment_filter_options(
    base_url: str,
    *,
    source_type: str | None = None,
) -> dict[str, Any]:
    """Fetch available categorical filters and observed numeric ranges."""

    return _get_json(
        base_url,
        "/api/v1/experiments/options",
        parameters={"source_type": source_type} if source_type else None,
    )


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


def get_formal_literature_samples(
    base_url: str,
    parameters: dict[str, str | int | None],
) -> dict[str, Any]:
    """Fetch formal Samples grouped from active release entities."""

    return _get_json(
        base_url,
        "/api/v1/literature/formal-samples",
        parameters={key: value for key, value in parameters.items() if value is not None},
    )


def get_formal_literature_sample(
    base_url: str,
    *,
    document_id: str,
    sample_id: str,
) -> dict[str, Any]:
    """Fetch one formal Sample and its explicitly linked entities."""

    return _get_json(
        base_url,
        f"/api/v1/literature/formal-samples/{sample_id}",
        parameters={"document_id": document_id},
    )


def preview_knowledge_document(
    base_url: str,
    *,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    """Parse and chunk a knowledge document without persistence."""

    response = _post(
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

    response = _post(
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


def create_literature_job(
    base_url: str,
    *,
    filename: str,
    content: bytes,
    title: str,
    document_type: str,
    language: str,
    rights_confirmed: bool,
    index_for_rag: bool = True,
) -> dict[str, Any]:
    """Register and locally preflight an uploaded literature source."""

    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs",
        files={"file": (filename, content)},
        data={
            "title": title,
            "document_type": document_type,
            "language": language,
            "rights_confirmed": str(rights_confirmed).lower(),
            "index_for_rag": str(index_for_rag).lower(),
        },
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def start_literature_job(
    base_url: str,
    *,
    job_id: str,
    mode: str,
    target_stage: str,
    confirm_real_api: bool = False,
    confirm_ai_final_review: bool = False,
    enforce_cumulative_budget: bool = True,
    ai_final_minimum_confidence: float = 0.8,
    budget: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Queue a mock-local or explicitly budgeted DeepSeek literature job."""

    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/start",
        json={
            "mode": mode,
            "target_stage": target_stage,
            "confirm_real_api": confirm_real_api,
            "confirm_ai_final_review": confirm_ai_final_review,
            "enforce_cumulative_budget": enforce_cumulative_budget,
            "ai_final_minimum_confidence": ai_final_minimum_confidence,
            "budget": budget,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def get_literature_jobs(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/jobs")


def get_literature_job(base_url: str, job_id: str) -> dict[str, Any]:
    return _get_json(base_url, f"/api/v1/literature/jobs/{job_id}")


def get_literature_budget_estimate(
    base_url: str,
    *,
    job_id: str,
    target_stage: str,
) -> dict[str, Any]:
    """Fetch a task-sized cumulative provider budget recommendation."""

    return _get_json(
        base_url,
        f"/api/v1/literature/jobs/{job_id}/budget-estimate",
        parameters={"target_stage": target_stage},
    )


def assess_literature_budget_with_deepseek(
    base_url: str, *, job_id: str, target_stage: str
) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/budget-estimate",
        json={"target_stage": target_stage, "confirm_real_api": True},
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def create_literature_batch(
    base_url: str,
    *,
    job_ids: list[str],
    mode: str,
    target_stage: str,
    confirm_real_api: bool = False,
    confirm_ai_final_review: bool = False,
    enforce_cumulative_budget: bool = True,
    ai_final_minimum_confidence: float = 0.8,
    aggregate_budget: dict[str, int] | None = None,
    document_budgets: dict[str, dict[str, int]] | None = None,
) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/batches",
        json={
            "job_ids": job_ids,
            "mode": mode,
            "target_stage": target_stage,
            "confirm_real_api": confirm_real_api,
            "confirm_ai_final_review": confirm_ai_final_review,
            "enforce_cumulative_budget": enforce_cumulative_budget,
            "ai_final_minimum_confidence": ai_final_minimum_confidence,
            "aggregate_budget": aggregate_budget,
            "document_budgets": document_budgets or {},
            "continue_on_document_error": True,
        },
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def start_literature_batch(base_url: str, batch_id: str) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/batches/{batch_id}/start",
        timeout=30.0,
    )
    response.raise_for_status()
    return response.json()


def get_literature_batches(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/batches")


def get_literature_catalog(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/catalog")


def get_literature_document(base_url: str, document_id: str) -> dict[str, Any]:
    return _get_json(base_url, f"/api/v1/literature/catalog/{document_id}")


def search_literature_facts(
    base_url: str,
    *,
    document_id: str | None = None,
    entity_type: str | None = None,
    query: str | None = None,
    limit: int = 100,
) -> dict[str, Any]:
    return _get_json(
        base_url,
        "/api/v1/literature/facts",
        parameters={
            key: value
            for key, value in {
                "document_id": document_id,
                "entity_type": entity_type,
                "query": query,
                "limit": limit,
            }.items()
            if value not in {None, ""}
        },
    )


def get_literature_analytics(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/analytics")


def download_literature_workbook(base_url: str, job_id: str) -> bytes:
    response = httpx.get(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/workbook",
        timeout=60.0,
    )
    response.raise_for_status()
    return response.content


def preflight_literature_review(
    base_url: str,
    *,
    job_id: str,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/review/preflight",
        files={"file": (filename, content)},
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def import_literature_review(
    base_url: str,
    *,
    job_id: str,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/review/import",
        files={"file": (filename, content)},
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def run_literature_ai_final_review(
    base_url: str,
    *,
    job_id: str,
    budget: dict[str, int],
    minimum_confidence: float = 0.8,
) -> dict[str, Any]:
    """Run an explicitly delegated evidence-bound AI final review."""

    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/review/ai-final",
        json={
            "confirm_ai_final_review": True,
            "budget": budget,
            "minimum_confidence": minimum_confidence,
        },
        timeout=3600.0,
    )
    response.raise_for_status()
    return response.json()


def release_literature_job(
    base_url: str,
    *,
    job_id: str,
    reviewer: str,
    confirm_release: bool,
) -> dict[str, Any]:
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/literature/jobs/{job_id}/release",
        json={"reviewer": reviewer, "confirm_release": confirm_release},
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def get_literature_releases(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/releases")


def get_literature_release_analytics(base_url: str) -> dict[str, Any]:
    return _get_json(base_url, "/api/v1/literature/releases/analytics")


def hybrid_search_literature(
    base_url: str,
    *,
    query: str,
    document_id: str | None = None,
    entity_type: str | None = None,
    limit: int = 50,
) -> dict[str, Any]:
    return _get_json(
        base_url,
        "/api/v1/literature/search",
        parameters={
            key: value
            for key, value in {
                "query": query,
                "document_id": document_id,
                "entity_type": entity_type,
                "limit": limit,
            }.items()
            if value not in {None, ""}
        },
    )


def preview_lab_report(
    base_url: str,
    *,
    filename: str,
    content: bytes,
) -> dict[str, Any]:
    """Extract reviewable fields from a laboratory report."""

    response = _post(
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

    response = _post(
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
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/assistant/query",
        json=payload,
        # The backend may use the complete DeepSeek read/retry window before it
        # returns a validated answer. A shorter frontend timeout made the first
        # cold request fail locally even though the provider later returned 200.
        timeout=_assistant_timeout_seconds(),
    )
    response.raise_for_status()
    return response.json()


def _assistant_timeout_seconds() -> float:
    """Return a deployment-tunable timeout that cannot regress below one cold call."""

    raw_value = os.getenv("AQUAPU_ASSISTANT_TIMEOUT_SECONDS", "").strip()
    if not raw_value:
        return _DEFAULT_ASSISTANT_TIMEOUT_SECONDS
    try:
        configured = float(raw_value)
    except ValueError:
        return _DEFAULT_ASSISTANT_TIMEOUT_SECONDS
    return min(900.0, max(120.0, configured))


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
    response = _post(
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
    data_source: str = "synthetic",
) -> dict[str, Any]:
    """Fetch descriptive property analysis and Spearman correlations."""

    return _get_json(
        base_url,
        f"/api/v1/analytics/properties/{target}",
        parameters={"group_by": group_by, "data_source": data_source},
    )


def get_formal_property_options(base_url: str) -> dict[str, Any]:
    """Fetch analyzable formal Measurement fields and unit partitions."""

    return _get_json(base_url, "/api/v1/analytics/formal-properties")


def get_formal_property_analytics(
    base_url: str,
    *,
    field_code: str,
    unit: str,
    group_by: str,
) -> dict[str, Any]:
    """Fetch evidence-bound analytics for one formal field and unit."""

    return _get_json(
        base_url,
        f"/api/v1/analytics/formal-properties/{field_code}",
        parameters={"unit": unit, "group_by": group_by},
    )


def train_property_model(
    base_url: str,
    *,
    target: str,
    model_scope: str,
    data_source: str = "synthetic",
    experiment_ids: list[str] | None = None,
    max_holdout_mae: float | None = None,
) -> dict[str, Any]:
    """Train, compare, and persist exploratory baseline models."""

    payload: dict[str, Any] = {
        "target": target,
        "model_scope": model_scope,
        "data_source": data_source,
    }
    if experiment_ids is not None:
        payload["experiment_ids"] = experiment_ids
    if max_holdout_mae is not None:
        payload["max_holdout_mae"] = max_holdout_mae
    response = _post(
        f"{base_url.rstrip('/')}/api/v1/models/train",
        json=payload,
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

    response = _post(
        f"{base_url.rstrip('/')}/api/v1/recommendations/generate",
        json=request,
        timeout=180.0,
    )
    response.raise_for_status()
    return response.json()


def generate_literature_baselines(
    base_url: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Find evidence-backed experimental starting points in formal releases."""

    response = _post(
        f"{base_url.rstrip('/')}/api/v1/recommendations/literature-baselines",
        json=request,
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def get_literature_baseline_options(base_url: str) -> dict[str, Any]:
    """Fetch formal-data-backed hints for the next-experiment form."""

    return _get_json(base_url, "/api/v1/recommendations/literature-baselines/options")


def generate_report(
    base_url: str,
    request: dict[str, Any],
) -> dict[str, Any]:
    """Generate and persist a traceable Markdown report."""

    response = _post(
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
    return cast(dict[str, Any], response.json())
