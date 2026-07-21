"""Streamlit human-review page for evidence-grounded literature extraction."""

import json
import os
from typing import Any

import httpx
import pandas as pd
import streamlit as st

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
    response = httpx.get(f"{API_BASE_URL}/api/v1{path}", timeout=30)
    response.raise_for_status()
    return response.json()


def _post(path: str, payload: dict[str, Any] | None = None) -> Any:
    response = httpx.post(
        f"{API_BASE_URL}/api/v1{path}",
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    return response.json()


def _context(document_id: str, page_numbers: list[int]) -> dict[str, Any]:
    pages = ",".join(str(value) for value in sorted(set(page_numbers)))
    return _get(f"/literature-reviews/context/{document_id}?pages={pages}")


def _source_panel(context: dict[str, Any]) -> None:
    for page in context.get("pages", []):
        with st.expander(f"Page {page['page_number']}", expanded=True):
            st.text(page["text"])
    for table in context.get("tables", []):
        with st.expander(
            f"Table {table['table_id']} · page {table['page_number']}",
            expanded=True,
        ):
            st.dataframe(table["rows"], use_container_width=True)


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
    actions = {
        "Approve": ("approved", original_value),
        "Edit and Approve": ("modified", edited),
        "Reject": ("rejected", None),
        "Mark as Not Found": ("modified", None),
        "Send for Reprocessing": ("needs_reprocessing", None),
    }
    columns = st.columns(len(actions))
    for column, (label, (status, value)) in zip(
        columns,
        actions.items(),
        strict=True,
    ):
        if column.button(label, key=f"{key_prefix}-{status}"):
            if not reviewer.strip():
                st.error("Reviewer is required.")
                continue
            reviewed_value: Any = value
            if status == "modified" and label == "Edit and Approve":
                try:
                    reviewed_value = json.loads(edited)
                except json.JSONDecodeError:
                    reviewed_value = edited
            _post(
                "/literature-reviews/decisions",
                {
                    "extraction_id": extraction_id,
                    "field_path": field_path,
                    "status": status,
                    "reviewed_by": reviewer,
                    "original_value": original_value,
                    "reviewed_value": reviewed_value,
                    "notes": notes
                    or ("Marked as not_found" if label == "Mark as Not Found" else None),
                },
            )
            st.success(f"Saved decision: {status}")


def _metadata_review() -> None:
    artifacts = _get("/literature-reviews/metadata")
    if not artifacts:
        st.info("No metadata review artifacts are available.")
        return
    by_id = {item["document_id"]: item for item in artifacts}
    document_id = st.selectbox("Document", sorted(by_id), key="metadata-document")
    artifact = by_id[document_id]
    rows = []
    for name in METADATA_FIELD_NAMES:
        field = artifact[name]
        rows.append(
            {
                "field": name,
                "normalized_value": field.get("normalized_value"),
                "confidence": field.get("confidence"),
                "status": field.get("status"),
                "page_number": field.get("page_number"),
                "source_quote": field.get("source_quote"),
                "warnings": field.get("warnings"),
            }
        )
    left, right = st.columns([1, 1])
    pages = [int(row["page_number"]) for row in rows if row["page_number"] is not None]
    with left:
        st.subheader("Parsed source")
        _source_panel(_context(document_id, pages))
    with right:
        st.subheader("Extracted metadata")
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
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
            original_value=field.get("normalized_value"),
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
    page_numbers = [
        field["page_number"] for field in item["fields"] if field.get("page_number") is not None
    ]
    left, right = st.columns([1, 1])
    with left:
        st.subheader("Related pages and tables")
        _source_panel(_context(item["record"]["document_id"], page_numbers))
    with right:
        st.subheader("Structured experiment")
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
        st.dataframe(pd.DataFrame(item["fields"]), use_container_width=True)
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
if st.button("Stage latest review artifacts"):
    result = _post("/literature-reviews/stage")
    st.success(
        f"Staged {result['metadata_documents']} metadata documents and "
        f"{result['experiments']} experiments."
    )
metadata_tab, experiment_tab = st.tabs(["Metadata Review", "Experiment Review"])
with metadata_tab:
    _metadata_review()
with experiment_tab:
    _experiment_review()
