"""Streamlit human-review page for evidence-grounded literature extraction."""

import json
import os
from typing import Any, cast
from urllib.parse import urlencode

import httpx
import pandas as pd
import streamlit as st

from frontend.review_action_contract import REVIEW_ACTIONS
from frontend.review_display import (
    compact_text,
    display_value,
    effective_value,
    evidence_locators,
    experiment_field_rows,
    metadata_rows,
    page_excerpt,
)

API_BASE_URL = os.getenv("FRONTEND_API_BASE_URL", "http://localhost:8000").rstrip("/")
METADATA_FIELD_NAMES = (
    "title",
    "authors",
    "year",
    "language",
    "document_type",
    "journal_or_university",
    "doi",
    "abstract",
    "keywords",
    "research_topic",
    "polymer_system",
    "substrate_types",
    "target_properties",
)


def _get(path: str) -> Any:
    response = httpx.get(
        f"{API_BASE_URL}/api/v1{path}",
        headers=_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def _auth_headers() -> dict[str, str] | None:
    token = os.getenv("AQUAPU_API_TOKEN", "").strip()
    return {"Authorization": f"Bearer {token}"} if token else None


def _post(path: str, payload: dict[str, Any] | None = None) -> Any:
    response = httpx.post(
        f"{API_BASE_URL}/api/v1{path}",
        json=payload,
        headers=_auth_headers(),
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def _show_api_error(action: str, exc: httpx.HTTPError) -> None:
    """Render a concise deployment error instead of exposing a traceback."""

    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        detail: str | None = None
        try:
            payload = exc.response.json()
            if isinstance(payload, dict):
                value = payload.get("detail")
                detail = value if isinstance(value, str) else None
        except (ValueError, json.JSONDecodeError):
            detail = None
        if status_code == 401:
            st.error(
                f"{action} was not authorized. Configure the same AQUAPU_API_TOKEN "
                "for both frontend and backend containers, then recreate them."
            )
            return
        if status_code == 500:
            st.error(
                f"{action} failed inside the backend. Ensure the deployment is running "
                "the latest main image and inspect the aquapu-backend logs."
            )
            return
        st.error(f"{action} failed (HTTP {status_code}): {detail or 'No detail returned.'}")
        return
    st.error(f"{action} could not reach the backend: {type(exc).__name__}.")


def _context(
    document_id: str,
    page_numbers: list[int],
    table_ids: list[str],
) -> dict[str, Any]:
    parameters = urlencode(
        {
            "pages": ",".join(str(value) for value in sorted(set(page_numbers))),
            "table_ids": ",".join(sorted(set(table_ids))),
        }
    )
    return cast(
        dict[str, Any],
        _get(f"/literature-reviews/context/{document_id}?{parameters}"),
    )


def _source_panel(context: dict[str, Any], source_quotes: list[str]) -> None:
    if not context.get("pages") and not context.get("tables"):
        st.info(
            "No evidence-bound page or table locator is available for this selection. "
            "The full document is intentionally not shown as related context."
        )
    missing_pages = context.get("missing_pages") or []
    missing_tables = context.get("missing_table_ids") or []
    if missing_pages or missing_tables:
        st.warning(
            "Unresolvable locators: "
            f"pages={missing_pages or 'none'}, tables={missing_tables or 'none'}."
        )
    for page in context.get("pages", []):
        page_label = f"Page {page['page_number']} · evidence excerpt"
        with st.expander(page_label, expanded=False):
            st.text(page_excerpt(page["text"], source_quotes))
    for table in context.get("tables", []):
        with st.expander(
            f"Table {table['table_id']} · page {table['page_number']}",
            expanded=False,
        ):
            if table.get("title"):
                st.caption(compact_text(table["title"]))
            rows = [
                [display_value(cell) if cell is not None else "" for cell in row]
                for row in table["rows"]
            ]
            st.dataframe(rows, width="stretch", hide_index=True)


def _decision_controls(
    *,
    extraction_id: str,
    field_path: str | None,
    original_value: Any,
    key_prefix: str,
) -> None:
    reviewer = st.text_input("Reviewer", key=f"{key_prefix}-reviewer")
    edited = st.text_area(
        "Reviewed value (JSON or text)",
        value=json.dumps(original_value, ensure_ascii=False),
        key=f"{key_prefix}-edited",
    )
    notes = st.text_input("Review notes", key=f"{key_prefix}-notes")
    columns = st.columns(len(REVIEW_ACTIONS))
    for column, action in zip(columns, REVIEW_ACTIONS, strict=True):
        if column.button(action.label, key=f"{key_prefix}-{action.key_suffix}"):
            if not reviewer.strip():
                st.error("Reviewer is required.")
                continue
            reviewed_value: Any = {
                "original": original_value,
                "edited": edited,
                "none": None,
            }[action.value_source]
            if action.value_source == "edited":
                try:
                    reviewed_value = json.loads(edited)
                except json.JSONDecodeError:
                    reviewed_value = edited
            _post(
                "/literature-reviews/decisions",
                {
                    "extraction_id": extraction_id,
                    "field_path": field_path,
                    "status": action.status,
                    "reviewed_by": reviewer,
                    "original_value": original_value,
                    "reviewed_value": reviewed_value,
                    "notes": notes
                    or (
                        "Marked as not_found"
                        if action.key_suffix == "mark-not-found"
                        else None
                    ),
                },
            )
            st.success(f"Saved decision: {action.status}")


def _metadata_review() -> None:
    artifacts = _get("/literature-reviews/metadata")
    if not artifacts:
        st.info("No metadata review artifacts are available.")
        return
    by_id = {item["document_id"]: item for item in artifacts}
    document_id = st.selectbox("Document", sorted(by_id), key="metadata-document")
    artifact = by_id[document_id]
    rows = metadata_rows(artifact, METADATA_FIELD_NAMES)
    left, right = st.columns([1, 1])
    metadata_fields = [artifact[name] for name in METADATA_FIELD_NAMES]
    pages, table_ids, source_quotes = evidence_locators(metadata_fields)
    with left:
        st.subheader("Parsed source")
        _source_panel(_context(document_id, pages, table_ids), source_quotes)
    with right:
        st.subheader("Extracted metadata")
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
        field_name = st.selectbox(
            "Field to review",
            METADATA_FIELD_NAMES,
            key="metadata-field",
        )
        field = artifact[field_name]
        st.code(field.get("source_quote") or "No source quote")
        _decision_controls(
            extraction_id=f"{document_id}:metadata:{field_name}",
            field_path=field_name,
            original_value=effective_value(field),
            key_prefix=f"metadata-{document_id}-{field_name}",
        )


def _experiment_review() -> None:
    queue = _get("/literature-reviews/experiments")
    if not queue:
        st.info("No staged experiment review records are available.")
        return
    by_id = {item["record"]["extraction_id"]: item for item in queue}
    extraction_id = st.selectbox("Experiment", sorted(by_id), key="experiment-id")
    item = by_id[extraction_id]
    artifact = item["artifact"]
    page_numbers, table_ids, source_quotes = evidence_locators(item["fields"])
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Related pages and tables")
        _source_panel(
            _context(item["record"]["document_id"], page_numbers, table_ids),
            source_quotes,
        )
    with right:
        st.subheader("Structured experiment")
        if artifact is None:
            st.error(
                item.get("artifact_error")
                or "The staged review artifact is unavailable. Restage it before review."
            )
            st.dataframe(
                pd.DataFrame(experiment_field_rows(item["fields"])),
                width="stretch",
                hide_index=True,
            )
            return
        st.json(
            {
                "source_experiment_id": artifact["source_experiment_id"],
                "components": artifact["components"],
                "process_conditions": artifact["process_conditions"],
                "characterization_results": artifact["characterization_results"],
                "test_conditions": artifact["test_conditions"],
                "warnings": artifact["extraction_warnings"],
            },
            expanded=False,
        )
        st.dataframe(
            pd.DataFrame(experiment_field_rows(item["fields"])),
            width="stretch",
            hide_index=True,
        )
        _decision_controls(
            extraction_id=extraction_id,
            field_path=None,
            original_value=artifact,
            key_prefix=f"experiment-{extraction_id}",
        )


st.set_page_config(page_title="Literature Extraction Review", layout="wide")
st.title("Literature Extraction Review")
st.caption(
    "Model output remains isolated from the formal experiment database until explicit approval."
)
write_token_configured = bool(os.getenv("AQUAPU_API_TOKEN", "").strip())
if not write_token_configured:
    st.info(
        "Review staging is disabled because this frontend container has no "
        "AQUAPU_API_TOKEN. Read-only review data remains available."
    )
if st.button("Stage latest review artifacts", disabled=not write_token_configured):
    try:
        result = _post("/literature-reviews/stage")
    except httpx.HTTPError as exc:
        _show_api_error("Review artifact staging", exc)
    else:
        st.success(
            f"Staged {result['metadata_documents']} metadata documents and "
            f"{result['experiments']} experiments."
        )
metadata_tab, experiment_tab = st.tabs(["Metadata Review", "Experiment Review"])
with metadata_tab:
    try:
        _metadata_review()
    except httpx.HTTPError as exc:
        _show_api_error("Metadata review loading", exc)
with experiment_tab:
    try:
        _experiment_review()
    except httpx.HTTPError as exc:
        _show_api_error("Experiment review loading", exc)
