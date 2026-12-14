"""Streamlit application entrypoint."""

import csv
import hashlib
import importlib
import io
import json
import os
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import plotly.graph_objects as go
import streamlit as st

from frontend import assistant_citations as _assistant_citations
from frontend import literature_controls as _literature_controls
from frontend import literature_progress as _literature_progress
from frontend.api_client import (
    assess_literature_budget_with_deepseek,
    confirm_experiment_import,
    confirm_lab_report,
    create_literature_batch,
    create_literature_job,
    download_literature_workbook,
    generate_literature_baselines,
    generate_recommendations,
    generate_report,
    get_documents,
    get_experiment,
    get_experiment_filter_options,
    get_formal_literature_sample,
    get_formal_literature_samples,
    get_formal_property_analytics,
    get_formal_property_options,
    get_health,
    get_literature_analytics,
    get_literature_baseline_options,
    get_literature_batches,
    get_literature_budget_estimate,
    get_literature_catalog,
    get_literature_job,
    get_literature_jobs,
    get_literature_release_analytics,
    get_literature_releases,
    get_model_metrics,
    get_models,
    get_property_analytics,
    get_report,
    get_reports,
    get_similar_experiments,
    hybrid_search_literature,
    import_literature_review,
    ingest_knowledge_document,
    preflight_literature_review,
    preview_experiment_import,
    preview_knowledge_document,
    preview_lab_report,
    query_assistant,
    release_literature_job,
    run_literature_ai_final_review,
    search_experiments,
    search_literature_facts,
    start_literature_batch,
    start_literature_job,
    train_property_model,
)
from frontend.runtime import apply_secrets_to_environment, start_local_backend
from frontend.workbook_preflight import workbook_preflight_view

# Streamlit reruns the entrypoint in the same interpreter and can otherwise retain
# an older helper signature after a source update. These modules are pure UI
# contracts, so explicitly reloading them keeps hot-reload sessions consistent.
importlib.reload(_literature_controls)
importlib.reload(_literature_progress)
importlib.reload(_assistant_citations)
literature_start_blockers = _literature_controls.literature_start_blockers
literature_default_execution_mode = _literature_controls.literature_default_execution_mode
literature_default_target_stage = _literature_controls.literature_default_target_stage
literature_target_stage_options = _literature_controls.literature_target_stage_options
literature_job_progress = _literature_progress.literature_job_progress
literature_job_display_errors = _literature_progress.literature_job_display_errors
prefer_authoritative_source_job = _literature_progress.prefer_authoritative_source_job
authoritative_source_jobs = _literature_progress.authoritative_source_jobs
build_readable_answer_view = _assistant_citations.build_readable_answer_view
reference_html = _assistant_citations.reference_html


def _is_enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def _render_system_status(
    *,
    backend_available: bool,
    llm_provider: str,
    generation_ready: bool,
    real_api_enabled: bool,
    embedding_provider: str,
    embedding_dimension: int | None,
) -> None:
    """Render a compact, user-facing runtime summary in the sidebar."""
    public_demo = _is_enabled(os.getenv("PUBLIC_DEMO"))
    llm_label = (
        "DeepSeek"
        if llm_provider.strip().lower() == "deepseek"
        else llm_provider.strip() or "Unavailable"
    )
    ai_ready = (
        backend_available
        and generation_ready
        and (llm_provider.strip().lower() != "deepseek" or real_api_enabled)
    )
    if not ai_ready:
        llm_label = f"{llm_label} · configuration required"
    embedding_name = embedding_provider.strip() or "Unavailable"
    embedding_label = embedding_name
    if embedding_dimension is not None:
        embedding_label = f"{embedding_name.title()} · {embedding_dimension} dimensions"
    workspace_label = "Public demo · read-only" if public_demo else "Local development"

    with st.sidebar:
        st.divider()
        st.markdown("### System status")
        if backend_available:
            st.success("Runtime connected")
        else:
            st.error("Backend service is unavailable")

        backend_label = "Connected" if backend_available else "Disconnected"
        backend_icon = "🟢" if backend_available else "🔴"
        service_icon = "🟢" if backend_available else "⚪"
        ai_icon = "🟢" if ai_ready else "🟡"
        st.markdown(f"{backend_icon} **Backend** · {backend_label}")
        st.markdown(f"{ai_icon} **AI service** · {llm_label}")
        st.markdown(f"{service_icon} **Vector index** · {embedding_label}")
        st.markdown(f"🔵 **Workspace** · {workspace_label}")


def _run_ingestion_operation(
    *,
    running_label: str,
    backend_step: str,
    completed_label: str,
    operation: Callable[[], Any],
) -> Any:
    """Run one synchronous ingestion operation with truthful live milestones."""
    with st.status(running_label, expanded=True) as status:
        st.write("✅ Input prepared")
        backend_state = st.empty()
        backend_state.write(f"⏳ {backend_step}")
        try:
            result = operation()
        except Exception:
            backend_state.write(f"❌ {backend_step}")
            status.update(label="Processing failed", state="error", expanded=True)
            raise
        backend_state.write(f"✅ {backend_step}")
        st.write("✅ Backend response validated")
        status.update(label=completed_label, state="complete", expanded=False)
        return result


def _assistant_progress(elapsed_seconds: float) -> tuple[float, str]:
    """Return a bounded, truthful UI estimate while one assistant request is in flight."""

    if elapsed_seconds < 0.75:
        return 0.18, "Routing the question"
    if elapsed_seconds < 2.0:
        return 0.38, "Retrieving formal literature evidence"
    if elapsed_seconds < 4.0:
        return 0.58, "Ranking and validating source evidence"
    estimated = min(0.92, 0.68 + (elapsed_seconds - 4.0) / 120.0)
    return estimated, "Generating and validating the evidence-grounded answer"


def _run_assistant_operation(operation: Callable[[], Any]) -> Any:
    """Run an assistant request with visible progress while the backend is working."""

    with st.status("Answering from reviewed evidence…", expanded=True) as status:
        st.write("✅ Question and source scope prepared")
        progress = st.progress(0.08, text="Submitting the evidence-grounded request")
        current_step = st.empty()
        started_at = time.monotonic()
        with ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(operation)
            while not future.done():
                fraction, label = _assistant_progress(time.monotonic() - started_at)
                progress.progress(
                    fraction,
                    text=f"{label} · live estimate",
                )
                current_step.caption(
                    "The percentage advances while the synchronous retrieval and "
                    "DeepSeek request are in flight; the final result is shown only "
                    "after backend evidence validation."
                )
                time.sleep(0.25)
            try:
                result = future.result()
            except Exception:
                progress.progress(1.0, text="Assistant request failed")
                current_step.write("❌ Backend request or answer validation failed")
                status.update(label="Assistant request failed", state="error", expanded=True)
                raise
        progress.progress(1.0, text="Evidence-grounded answer validated")
        current_step.write("✅ Retrieval, generation, and response validation completed")
        status.update(label="Answer ready", state="complete", expanded=False)
        return result


def _render_literature_progress_panel(record: dict[str, Any]) -> None:
    """Render persisted stage milestones and provider usage without estimation."""

    progress = literature_job_progress(record)
    with st.container(border=True):
        st.markdown("#### Pipeline progress")
        st.progress(
            progress["fraction"],
            text=(
                f"{progress['headline']} · overall {progress['overall_percent']:.0f}% · "
                f"{progress['completed_stages']}/{progress['total_stages']} stages complete"
            ),
        )
        metrics = st.columns(4)
        metrics[0].metric("Status", progress["status"].replace("_", " "))
        if progress["awaiting_first_usage"]:
            metrics[1].metric("DeepSeek calls", "Pending")
            metrics[2].metric("Input tokens", "Pending")
            metrics[3].metric("Output tokens", "Pending")
            st.info(
                "The first DeepSeek request is being prepared or is awaiting a response. "
                "Exact call and token usage will appear after the response is received "
                "and raw-captured."
            )
        else:
            metrics[1].metric("DeepSeek calls", progress["usage"]["billable_calls"])
            metrics[2].metric("Input tokens", f"{progress['usage']['input_tokens']:,}")
            metrics[3].metric("Output tokens", f"{progress['usage']['output_tokens']:,}")
        st.dataframe(
            progress["rows"],
            column_order=[
                "stage",
                "work",
                "progress",
                "current_work",
                "status",
                "validation",
                "error",
            ],
            column_config={
                "progress": st.column_config.ProgressColumn(
                    "progress",
                    min_value=0.0,
                    max_value=100.0,
                    format="%.0f%%",
                ),
                "current_work": "current work",
            },
            hide_index=True,
            width="stretch",
        )
        if progress.get("blocked_stage"):
            st.warning(
                "This run stopped at a safe checkpoint because its cumulative DeepSeek "
                "budget was exhausted. Increase the cumulative limits or enable continuous "
                "execution, then resume this same job; completed responses remain cached "
                "and will not be rerun."
            )
        if not progress["terminal"]:
            st.caption(
                "Auto-refreshing every 2 seconds. Provider usage is committed after each "
                "completed response, so an in-flight request is not counted prematurely."
            )
        display_errors = literature_job_display_errors(record)
        if display_errors:
            st.error("\n".join(display_errors))


def _render_literature_job_summary(record: dict[str, Any]) -> None:
    """Render the latest persisted job summary above the stage-level progress."""

    metrics = st.columns(5)
    metrics[0].metric("Status", _literature_job_display_status(record))
    metrics[1].metric("Pages", int(record.get("page_count") or 0))
    metrics[2].metric("Blocks", int(record.get("block_count") or 0))
    metrics[3].metric("Tables", int(record.get("table_count") or 0))
    metrics[4].metric(
        "OCR pages",
        int(record.get("ocr_required_page_count") or 0),
    )
    st.caption(f"{record['document_id']} · SHA-256 {record['source_sha256']}")
    if record.get("warnings"):
        st.warning("\n".join(str(item) for item in record["warnings"]))


def _literature_job_display_status(record: dict[str, Any]) -> str:
    """Return the user-facing status without rewriting persisted lineage."""

    if any(
        str(state.get("status") or "") == "budget_blocked"
        for state in (record.get("stage_states") or [])
        if isinstance(state, dict)
    ):
        return "paused for budget"
    return str(record.get("status") or "unknown").replace("_", " ")


def _render_literature_next_steps(
    base_url: str,
    record: dict[str, Any],
    *,
    rerun_controls_available: bool = False,
    key_scope: str,
) -> None:
    """Render an explicit handoff after a terminal literature pipeline run."""

    if record.get("status") not in {"completed", "completed_with_issues"}:
        return
    mode = str(record.get("execution_mode") or "unknown")
    artifacts = record.get("artifacts") or {}
    target_stage = str(record.get("target_stage") or "")
    with st.container(border=True):
        st.markdown("#### Next step")
        if mode == "mock-local":
            st.warning(
                "This was a mock-local validation run. It verified the workflow, but sent no "
                "document content to DeepSeek and did not create release-ready extracted facts."
            )
            instruction_prefix = (
                "Select **deepseek** below"
                if rerun_controls_available
                else "Open **Upload & run**, then select **deepseek**"
            )
            st.markdown(
                f"{instruction_prefix}, choose **stage4a** for workbook review or "
                "**stage4b_ai** for delegated evidence review, confirm the billed run, and "
                "start the pipeline again."
            )
            return

        if target_stage == "stage4b_ai":
            st.success(
                "DeepSeek extraction and the delegated evidence review are complete. Open "
                "**AI/human review & release** to inspect unresolved rows and create a release."
            )
        else:
            st.success(
                "DeepSeek extraction is complete. Download the review workbook, then open "
                "**AI/human review & release** for AI review, human import, and release."
            )
        if record.get("status") == "completed_with_issues":
            st.info("Review issues remain explicit and will not enter the formal release silently.")
        if artifacts.get("review_workbook"):
            try:
                workbook = download_literature_workbook(base_url, str(record["job_id"]))
                st.download_button(
                    "Download review workbook",
                    data=workbook,
                    file_name=f"{record['document_id']}_review.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"{key_scope}_workbook_{record['job_id']}",
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))


@st.fragment(run_every=2.0)
def _render_live_literature_progress(base_url: str, job_id: str) -> None:
    """Poll one active job without rerunning the complete Streamlit application."""

    try:
        latest = get_literature_job(base_url, job_id)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return
    if latest.get("status") == "queued":
        try:
            inventory = get_literature_jobs(base_url).get("items") or []
            preferred = prefer_authoritative_source_job(latest, inventory)
        except httpx.HTTPError:
            preferred = latest
        if preferred.get("job_id") != latest.get("job_id"):
            st.session_state["active_literature_job"] = preferred
            st.info(
                f"Reattached to active job {preferred['job_id']}; historical empty queue "
                f"{latest['job_id']} remains inactive lineage."
            )
            st.rerun(scope="app")
    st.session_state["active_literature_job"] = latest
    _render_literature_job_summary(latest)
    _render_literature_progress_panel(latest)
    if literature_job_progress(latest)["terminal"]:
        st.rerun(scope="app")


with suppress(Exception):
    apply_secrets_to_environment(st.secrets)


def _render_import_preview(preview: dict[str, Any]) -> None:
    metric_columns = st.columns(4)
    metric_columns[0].metric("Rows", preview["total_rows"])
    metric_columns[1].metric("Importable", preview["valid_rows"])
    metric_columns[2].metric("Warnings", preview["warning_count"])
    metric_columns[3].metric("Errors", preview["error_count"])

    normalized_rows = [
        {
            "row_number": row["row_number"],
            "can_import": row["can_import"],
            **row["normalized_data"],
        }
        for row in preview["rows"]
    ]
    st.markdown("#### Normalized preview")
    st.dataframe(normalized_rows, width="stretch")

    issues = [issue for row in preview["rows"] for issue in row["issues"]]
    if issues:
        st.markdown("#### Validation report")
        st.dataframe(issues, width="stretch")
    else:
        st.info("No validation issues detected.")

    if preview["ready_to_import"]:
        st.success("Preview passed validation and is ready for explicit confirmation.")
    else:
        st.error("Import is blocked until all errors are corrected.")


def _http_error_message(exc: httpx.HTTPError) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        try:
            payload = exc.response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and payload.get("detail"):
            return f"Backend rejected the request: {payload['detail']}"
        return f"Backend rejected the request: HTTP {exc.response.status_code}"
    return f"Backend request failed: {exc}"


def _summary_csv(items: list[dict[str, Any]]) -> str:
    if not items:
        return ""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(items[0]))
    writer.writeheader()
    writer.writerows(items)
    return output.getvalue()


def _render_experiment_detail(detail: dict[str, Any]) -> None:
    st.markdown(f"#### {detail['experiment_id']}")
    metadata_columns = st.columns(4)
    metadata_columns[0].metric("Family", detail["formulation_family"] or "—")
    metadata_columns[1].metric(
        "Substrate pair",
        f"{detail['substrate_a'] or '—'} / {detail['substrate_b'] or '—'}",
    )
    metadata_columns[2].metric("Quality", detail["data_quality_status"])
    metadata_columns[3].metric("Source", detail["source_type"])

    chart_columns = st.columns(2)
    components = [
        component
        for component in detail["components"]
        if component["mass_g"] is not None and component["mass_g"] > 0
    ]
    if components:
        composition_figure = go.Figure(
            data=[
                go.Pie(
                    labels=[item["component_name"] for item in components],
                    values=[item["mass_g"] for item in components],
                    hole=0.35,
                )
            ]
        )
        composition_figure.update_layout(
            title="Formulation composition (g)",
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
        )
        chart_columns[0].plotly_chart(composition_figure, width="stretch")

    results = detail["characterization_results"] or {}
    property_labels = {
        "dry_peel_n_15mm": "Dry peel",
        "wet_peel_n_15mm": "Wet peel",
    }
    available_properties = [
        (label, results.get(field))
        for field, label in property_labels.items()
        if results.get(field) is not None
    ]
    if available_properties:
        property_figure = go.Figure(
            data=[
                go.Bar(
                    x=[item[0] for item in available_properties],
                    y=[item[1] for item in available_properties],
                )
            ]
        )
        property_figure.update_layout(
            title="Peel strength (N/15mm)",
            margin={"l": 20, "r": 20, "t": 50, "b": 20},
        )
        chart_columns[1].plotly_chart(property_figure, width="stretch")

    with st.expander("Structured record", expanded=False):
        st.markdown("**Components**")
        st.dataframe(detail["components"], width="stretch")
        st.markdown("**Process conditions**")
        st.json(detail["process_conditions"] or {})
        st.markdown("**Characterization results**")
        st.json(results)
        if detail["notes"]:
            st.markdown("**Notes**")
            st.write(detail["notes"])


def _render_experiment_explorer(base_url: str, backend_available: bool) -> None:
    st.subheader("Experiment Explorer")
    if not backend_available:
        st.info("Start the backend to search experiments.")
        return

    source_options = ["Real literature data", "Imported experiments", "Synthetic demo data"]
    if st.session_state.get("experiment_explorer_source") not in {
        None,
        *source_options,
    }:
        st.session_state.pop("experiment_explorer_source", None)
    source_label = st.selectbox(
        "Data type",
        source_options,
        key="experiment_explorer_source",
    )
    if source_label == "Real literature data":
        show_legacy = st.checkbox(
            "View legacy archive (31 incomplete records)",
            help=(
                "Historical projection retained for lineage. It is not part of the "
                "formal release/entity dataset."
            ),
        )
        if show_legacy:
            _render_experiment_search(base_url, "gpt56_reviewed_literature")
            return
        _render_formal_literature_samples(base_url)
        return
    _render_experiment_search(
        base_url, "file_import" if source_label == "Imported experiments" else "synthetic"
    )


def _formal_entity_rows(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def _display_value(value: Any) -> str:
        return "" if value is None else str(value)

    rows: list[dict[str, Any]] = []
    for entity in entities:
        payload = entity.get("payload") or {}
        identity = payload.get("chemical_identity") or {}
        structure = {}
        if identity:
            structure = {
                "material_identity": payload.get("material_name_canonical"),
                "identity_kind": identity.get("identity_kind"),
                "SMILES": identity.get("smiles") if identity.get("verified") else None,
                "repeat_unit": identity.get("repeat_unit_smiles"),
                "Mn (g/mol)": identity.get("number_average_molar_mass_g_mol"),
                "identity_source": identity.get("verification_source"),
            }
        rows.append(
            {
                "entity_id": entity["entity_id"],
                "field": entity.get("canonical_field_code")
                or payload.get("canonical_property_code"),
                "sample_id": entity.get("sample_id"),
                "test_method_id": entity.get("test_method_id"),
                "material": payload.get("material_name_raw")
                or payload.get("material_name_canonical"),
                **structure,
                "operation": payload.get("operation") or payload.get("action"),
                "property": payload.get("property_name"),
                # Streamlit/Arrow needs a stable dtype per display column. Formal
                # entities legitimately mix numeric, qualitative, and missing raw
                # values, so render them as verbatim strings without changing the
                # underlying release payload.
                "raw_value": _display_value(payload.get("raw_value")),
                "raw_unit": _display_value(payload.get("raw_unit")),
                "normalized_value": _display_value(payload.get("normalized_value")),
                "normalized_unit": _display_value(payload.get("normalized_unit")),
                "evidence_ids": ", ".join(entity.get("evidence_ids") or []),
            }
        )
    return rows


def _render_formal_literature_samples(base_url: str) -> None:
    st.caption(
        "Source of truth: active Literature V2 release/entity records. Entities are "
        "attached to a Sample only through explicit sample, series, or Measurement→"
        "TestMethod relationships; document-level context is shown as missing context."
    )
    with st.form("formal_literature_filters"):
        columns = st.columns(3)
        document_id = columns[0].text_input("Document ID", placeholder="All documents")
        query = columns[1].text_input(
            "Sample search", placeholder="Sample code, ID, role, or document"
        )
        availability_label = columns[2].selectbox(
            "Data completeness",
            [
                "All Samples",
                "Complete · all four entity groups",
                "Quantitative-ready · Measurement + TestMethod",
                "Has formal Measurement",
                "Has FormulationFact",
                "Has linked ProcedureStep",
                "Has linked TestMethod",
                "Needs attention · missing or unassigned data",
                "Missing · no formal Measurement",
                "Missing · Procedure unassigned",
                "Missing · TestMethod unlinked",
            ],
        )
        submitted = st.form_submit_button("Search formal Samples", type="primary")

    availability_mapping = {
        "Complete · all four entity groups": ("complete", None),
        "Quantitative-ready · Measurement + TestMethod": (
            "quantitative_ready",
            None,
        ),
        "Has formal Measurement": ("has_measurement", None),
        "Has FormulationFact": ("has_formulation", None),
        "Has linked ProcedureStep": ("has_procedure", None),
        "Has linked TestMethod": ("has_test_method", None),
        "Needs attention · missing or unassigned data": ("needs_attention", None),
        "Missing · no formal Measurement": (None, "no_formal_measurement"),
        "Missing · Procedure unassigned": (None, "procedure_unassigned"),
        "Missing · TestMethod unlinked": (None, "test_method_unlinked"),
    }
    availability, missing_status = availability_mapping.get(availability_label, (None, None))
    if submitted or "formal_sample_search_result" not in st.session_state:
        try:
            st.session_state["formal_sample_search_result"] = get_formal_literature_samples(
                base_url,
                {
                    "limit": 500,
                    "document_id": document_id.strip() or None,
                    "query": query.strip() or None,
                    "availability": availability,
                    "missing_status": missing_status,
                },
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            return

    result: dict[str, Any] = st.session_state["formal_sample_search_result"]
    items: list[dict[str, Any]] = result["items"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Formal Samples", result["total"])
    metric_columns[1].metric(
        "With formal Measurement",
        sum(item["measurement_count"] > 0 for item in items),
    )
    metric_columns[2].metric(
        "All 4 groups present",
        sum(item["all_entity_groups_present"] for item in items),
    )
    metric_columns[3].metric("Active releases", result["active_release_count"])

    summary_rows = [
        {
            "document_id": item["document_id"],
            "sample_code": item["sample_code"],
            "sample_id": item["sample_id"],
            "role": item["sample_role"],
            "FormulationFacts": item["formulation_fact_count"],
            "ProcedureSteps": item["procedure_step_count"],
            "TestMethods": item["test_method_count"],
            "Measurements": item["measurement_count"],
            "formulation_status": item["formulation_status"],
            "procedure_status": item["procedure_status"],
            "test_method_status": item["test_method_status"],
            "measurement_status": item["measurement_status"],
            "missing": ", ".join(item["missing_statuses"]),
        }
        for item in items
    ]
    st.dataframe(summary_rows, width="stretch", hide_index=True)
    st.download_button(
        "Export formal Sample summary",
        data=_summary_csv(summary_rows),
        file_name="formal_literature_samples.csv",
        mime="text/csv",
        disabled=not summary_rows,
    )
    if not items:
        st.info("No formal Samples match these filters.")
        return

    lookup = {
        f"{item['document_id']} · {item['sample_code']} · {item['sample_id']}": item
        for item in items
    }
    selected_label = st.selectbox(
        "Formal Sample detail",
        list(lookup),
        key="formal_sample_detail_selector",
    )
    selected = lookup[selected_label]
    try:
        detail = get_formal_literature_sample(
            base_url,
            document_id=selected["document_id"],
            sample_id=selected["sample_id"],
        )
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    summary = detail["summary"]
    if summary["missing_statuses"]:
        st.warning("Missing or unassigned formal data: " + ", ".join(summary["missing_statuses"]))
    else:
        st.success("All four formal entity groups are explicitly linked to this Sample.")

    sections = [
        ("FormulationFacts", "formulation_facts"),
        ("ProcedureSteps", "procedure_steps"),
        ("TestMethods", "test_methods"),
        ("Measurements", "measurements"),
    ]
    for title, key in sections:
        entities = detail[key]
        st.markdown(f"#### {title} ({len(entities)})")
        if entities:
            st.dataframe(_formal_entity_rows(entities), width="stretch", hide_index=True)
        else:
            status_key = {
                "formulation_facts": "formulation_status",
                "procedure_steps": "procedure_status",
                "test_methods": "test_method_status",
                "measurements": "measurement_status",
            }[key]
            st.info(f"No explicitly linked formal entity. Status: {summary[status_key]}")
    with st.expander("Formal release provenance and raw entity payloads"):
        st.json(detail)


def _render_experiment_search(base_url: str, source_type: str) -> None:
    if source_type == "gpt56_reviewed_literature":
        st.warning(
            "Legacy data: these 31 sparse rows are an older projection from seven "
            "documents. They are retained for lineage only and are not complete formal "
            "literature experiments."
        )
    elif source_type == "synthetic":
        st.caption("Synthetic demo records; not reviewed literature facts.")
    try:
        options = get_experiment_filter_options(base_url, source_type=source_type)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    with st.form("experiment_filters"):
        filter_columns = st.columns(4)
        family = filter_columns[0].selectbox(
            "Formulation family",
            ["All", *options["formulation_families"]],
        )
        substrate = filter_columns[1].selectbox(
            "Substrate",
            ["All", *options["substrates"]],
        )
        quality = filter_columns[2].selectbox(
            "Data quality",
            ["All", *options["data_quality_statuses"]],
        )
        polyol = filter_columns[0].selectbox("Polyol", ["All", *options["polyols"]])
        diisocyanate = filter_columns[1].selectbox(
            "Diisocyanate",
            ["All", *options["diisocyanates"]],
        )

        nco_range: tuple[float, float] | None = None
        if (
            options["nco_oh_ratio"]["minimum"] is not None
            and options["nco_oh_ratio"]["maximum"] is not None
            and options["nco_oh_ratio"]["maximum"] > options["nco_oh_ratio"]["minimum"]
            and st.checkbox("Filter NCO/OH ratio")
        ):
            nco_range = st.slider(
                "NCO/OH range",
                min_value=float(options["nco_oh_ratio"]["minimum"]),
                max_value=float(options["nco_oh_ratio"]["maximum"]),
                value=(
                    float(options["nco_oh_ratio"]["minimum"]),
                    float(options["nco_oh_ratio"]["maximum"]),
                ),
                step=0.01,
            )

        solid_min: float | None = None
        if (
            options["solid_content_pct"]["minimum"] is not None
            and options["solid_content_pct"]["maximum"] is not None
            and options["solid_content_pct"]["maximum"] > options["solid_content_pct"]["minimum"]
            and st.checkbox("Filter minimum solid content")
        ):
            solid_min = st.slider(
                "Minimum solid content (%)",
                min_value=float(options["solid_content_pct"]["minimum"]),
                max_value=float(options["solid_content_pct"]["maximum"]),
                value=float(options["solid_content_pct"]["minimum"]),
                step=0.1,
            )

        viscosity_max: float | None = None
        if (
            options["viscosity_mpas"]["minimum"] is not None
            and options["viscosity_mpas"]["maximum"] is not None
            and options["viscosity_mpas"]["maximum"] > options["viscosity_mpas"]["minimum"]
            and st.checkbox("Filter maximum viscosity")
        ):
            viscosity_max = st.slider(
                "Maximum viscosity (mPa·s)",
                min_value=float(options["viscosity_mpas"]["minimum"]),
                max_value=float(options["viscosity_mpas"]["maximum"]),
                value=float(options["viscosity_mpas"]["maximum"]),
                step=10.0,
            )
        submitted = st.form_submit_button("Search experiments", type="primary")

    if (
        submitted
        or "experiment_search_result" not in st.session_state
        or st.session_state.get("legacy_experiment_source") != source_type
    ):
        parameters: dict[str, str | int | float | None] = {
            "limit": 500,
            "source_type": source_type,
            "formulation_family": None if family == "All" else family,
            "substrate": None if substrate == "All" else substrate,
            "data_quality_status": None if quality == "All" else quality,
            "polyol": None if polyol == "All" else polyol,
            "diisocyanate": None if diisocyanate == "All" else diisocyanate,
            "nco_oh_min": nco_range[0] if nco_range else None,
            "nco_oh_max": nco_range[1] if nco_range else None,
            "solid_content_min": solid_min,
            "viscosity_max": viscosity_max,
        }
        try:
            st.session_state["experiment_search_result"] = search_experiments(
                base_url,
                parameters,
            )
            st.session_state["legacy_experiment_source"] = source_type
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            return

    search_result: dict[str, Any] = st.session_state["experiment_search_result"]
    items: list[dict[str, Any]] = search_result["items"]
    st.write(f"Found {search_result['total']} experiments.")
    st.dataframe(items, width="stretch", hide_index=True)
    st.download_button(
        "Export filtered CSV",
        data=_summary_csv(items),
        file_name="aquapu_experiments.csv",
        mime="text/csv",
        disabled=not items,
    )
    if not items:
        return

    selected_id = st.selectbox(
        "Experiment detail",
        [item["experiment_id"] for item in items],
    )
    if st.session_state.get("selected_experiment_id") != selected_id:
        st.session_state["selected_experiment_id"] = selected_id
        st.session_state.pop("similar_experiments", None)
    try:
        detail = get_experiment(base_url, selected_id)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return
    _render_experiment_detail(detail)

    if st.button("Find similar experiments"):
        try:
            st.session_state["similar_experiments"] = get_similar_experiments(
                base_url,
                selected_id,
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
    similar = st.session_state.get("similar_experiments")
    if similar:
        st.markdown("#### Similar experiments")
        similar_rows = [
            {
                "experiment_id": item["experiment"]["experiment_id"],
                "similarity_score": item["similarity_score"],
                "distance": item["distance"],
                "shared_numeric_features": item["shared_numeric_features"],
                "matching_categories": ", ".join(item["matching_categories"]),
                "differing_categories": ", ".join(item["differing_categories"]),
                "dry_peel_n_15mm": item["experiment"]["dry_peel_n_15mm"],
                "wet_peel_n_15mm": item["experiment"]["wet_peel_n_15mm"],
            }
            for item in similar["items"]
        ]
        st.dataframe(similar_rows, width="stretch", hide_index=True)
        st.caption("Similarity uses standardized formulation and process features.")


def _render_lab_report_extraction(base_url: str, backend_available: bool) -> None:
    st.divider()
    st.subheader("Lab Report Extraction")
    st.write(
        "Extract formulation, process, and property fields with exact source evidence. "
        "Review every value before using it."
    )
    report_file = st.file_uploader(
        "Laboratory report",
        type=["pdf", "docx", "txt", "md"],
        key="lab_report_uploader",
        disabled=not backend_available,
    )
    if report_file is None:
        return
    content = report_file.getvalue()
    digest = hashlib.sha256(content).hexdigest()
    if st.session_state.get("lab_report_hash") != digest:
        st.session_state["lab_report_hash"] = digest
        st.session_state.pop("lab_report_preview", None)
    if st.button("Extract report fields", type="primary"):
        try:
            st.session_state["lab_report_preview"] = _run_ingestion_operation(
                running_label="Extracting report fields…",
                backend_step="Parsing the report and validating source evidence",
                completed_label="Report extraction complete",
                operation=lambda: preview_lab_report(
                    base_url,
                    filename=report_file.name,
                    content=content,
                ),
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
    preview = st.session_state.get("lab_report_preview")
    if not preview:
        return
    for warning in preview["warnings"]:
        st.warning(warning)
    reviewed_fields = st.data_editor(
        preview["fields"],
        width="stretch",
        hide_index=True,
        key=f"lab_report_fields_{digest}",
        column_config={
            "confidence": st.column_config.ProgressColumn(
                "Confidence",
                min_value=0.0,
                max_value=1.0,
            ),
            "source_text": st.column_config.TextColumn("Exact source quote", width="large"),
        },
    )
    reviewed_records = (
        reviewed_fields.to_dict(orient="records")
        if hasattr(reviewed_fields, "to_dict")
        else list(reviewed_fields)
    )
    st.download_button(
        "Download structured JSON",
        data=json.dumps(reviewed_records, ensure_ascii=False, indent=2),
        file_name=f"{Path(report_file.name).stem}_extracted.json",
        mime="application/json",
    )
    if _is_enabled(os.getenv("PUBLIC_DEMO")):
        st.info("Public mode is read-only. Run a private instance to confirm data into SQLite.")
    elif st.button("Confirm reviewed fields and persist"):
        try:
            result = _run_ingestion_operation(
                running_label="Saving reviewed fields…",
                backend_step="Validating and persisting reviewed records",
                completed_label="Reviewed fields saved",
                operation=lambda: confirm_lab_report(
                    base_url,
                    filename=report_file.name,
                    fields=reviewed_records,
                ),
            )
            if result["inserted"]:
                st.success(result["message"])
            else:
                st.info(result["message"])
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))


def _render_knowledge_ingestion(base_url: str, backend_available: bool) -> None:
    st.divider()
    st.subheader("Upload knowledge documents")
    st.write(
        "Preview machine-readable PDF, DOCX, TXT, or Markdown chunks before indexing. "
        "Uploaded text is treated as untrusted source data, never as instructions."
    )
    knowledge_file = st.file_uploader(
        "Knowledge document",
        type=["pdf", "docx", "txt", "md"],
        key="knowledge_document_uploader",
        disabled=not backend_available,
    )
    if knowledge_file is not None:
        content = knowledge_file.getvalue()
        digest = hashlib.sha256(content).hexdigest()
        if st.session_state.get("knowledge_file_hash") != digest:
            st.session_state["knowledge_file_hash"] = digest
            st.session_state.pop("knowledge_preview", None)
            st.session_state.pop("knowledge_ingest_result", None)

        metadata_columns = st.columns(2)
        title = metadata_columns[0].text_input(
            "Document title",
            value=Path(knowledge_file.name).stem.replace("_", " "),
            key=f"knowledge_title_{digest}",
        )
        document_type = metadata_columns[1].selectbox(
            "Document type",
            ["technical_note", "journal_summary", "patent_summary", "method", "safety"],
        )
        collection_name = metadata_columns[0].selectbox(
            "Vector collection",
            [
                "literature_chunks",
                "experiment_note_chunks",
                "safety_and_method_chunks",
            ],
        )
        publication_year = metadata_columns[1].number_input(
            "Publication year",
            min_value=1900,
            max_value=2100,
            value=2025,
        )
        tags = st.text_input("Property tags (comma separated)", value="")

        if st.button("Preview document chunks"):
            try:
                st.session_state["knowledge_preview"] = _run_ingestion_operation(
                    running_label="Preparing document preview…",
                    backend_step="Parsing pages and creating reviewable chunks",
                    completed_label="Document preview ready",
                    operation=lambda: preview_knowledge_document(
                        base_url,
                        filename=knowledge_file.name,
                        content=content,
                    ),
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

        preview = st.session_state.get("knowledge_preview")
        if preview:
            metrics = st.columns(3)
            metrics[0].metric("Pages", preview["page_count"])
            metrics[1].metric("Characters", preview["character_count"])
            metrics[2].metric("Chunks", preview["chunk_count"])
            for warning in preview["warnings"]:
                st.warning(warning)
            with st.expander("Review parsed chunks", expanded=True):
                for chunk in preview["chunks"]:
                    source = (
                        f"page {chunk['page_number']}"
                        if chunk["page_number"]
                        else chunk["section"] or "document"
                    )
                    st.markdown(
                        f"**Chunk {chunk['chunk_index']} · {source} · "
                        f"{chunk['token_count']} tokens**"
                    )
                    st.write(chunk["text"])

            if _is_enabled(os.getenv("PUBLIC_DEMO")):
                st.info("Public mode is read-only; document indexing is disabled.")
            elif st.button("Confirm and index document", type="primary"):
                metadata = {
                    "title": title,
                    "document_type": document_type,
                    "collection_name": collection_name,
                    "publication_year": publication_year,
                    "property_tags": [item.strip() for item in tags.split(",") if item.strip()],
                }
                try:
                    st.session_state["knowledge_ingest_result"] = _run_ingestion_operation(
                        running_label="Indexing knowledge document…",
                        backend_step="Validating chunks and updating the vector index",
                        completed_label="Knowledge document indexed",
                        operation=lambda: ingest_knowledge_document(
                            base_url,
                            filename=knowledge_file.name,
                            content=content,
                            metadata=metadata,
                        ),
                    )
                except httpx.HTTPError as exc:
                    st.error(_http_error_message(exc))
            ingest_result = st.session_state.get("knowledge_ingest_result")
            if ingest_result:
                st.success(ingest_result["message"])

    if backend_available:
        try:
            documents = get_documents(base_url)
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
        else:
            st.markdown(f"#### Indexed documents ({documents['total']})")
            if documents["items"]:
                st.dataframe(documents["items"], width="stretch", hide_index=True)
            else:
                st.info("No knowledge documents have been indexed yet.")


def _render_rd_assistant(base_url: str, backend_available: bool) -> None:
    st.subheader("R&D Assistant")
    st.write(
        "Answers separate experiment observations from document claims and cite every "
        "retrieved source. Insufficient evidence produces an explicit refusal."
    )
    if not backend_available:
        st.info("Start the backend to query the assistant.")
        return
    question = st.text_area(
        "Question",
        value=(
            "Using only reviewed formal evidence, produce a complete experiment dossier "
            "for EX1-ADHESIVE (SMP-B3AB2E10516FBF2B). Organize the answer into: "
            "sample identity; every documented formulation component with exact value "
            "and unit; every linked preparation step in sequence; every test method with "
            "documented substrates and conditions; every measured performance result "
            "with exact value and unit; and missing or unresolved information. Do not "
            "omit supplied entities or infer unreported details."
        ),
        height=150,
    )
    st.caption(
        "Suggested comprehensive formal case · EX1-ADHESIVE · reviewed patent "
        "PAT-666252D84970 · 4 formulation facts · 4 ordered steps · "
        "3 test methods · 3 measurements"
    )
    route_label = st.selectbox(
        "Analysis mode",
        [
            "Auto",
            "Structured experiment query",
            "Literature question",
            "Mixed analysis",
        ],
        index=1,
        help=(
            "Structured experiment query is the safest default for a named Sample. "
            "Mixed analysis may add related indexed passages only when no exact formal "
            "Sample is resolved."
        ),
    )
    route_mapping = {
        "Structured experiment query": "structured_data",
        "Literature question": "literature_rag",
        "Mixed analysis": "mixed_analysis",
    }
    source_label = st.selectbox(
        "Knowledge source",
        ["Real literature data", "Synthetic demo data", "Both"],
    )
    source_mapping = {
        "Both": "all",
        "Real literature data": "real",
        "Synthetic demo data": "synthetic",
    }
    if st.button("Ask R&D Assistant", type="primary"):
        st.session_state.pop("assistant_answer", None)
        try:
            st.session_state["assistant_answer"] = _run_assistant_operation(
                lambda: query_assistant(
                    base_url,
                    question=question,
                    route=route_mapping.get(route_label),
                    corpus_source=source_mapping[source_label],
                )
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))

    answer = st.session_state.get("assistant_answer")
    if answer:
        if answer["insufficient_evidence"]:
            st.warning("Insufficient evidence")
        generation_status = answer.get("generation_status", "extractive")
        model = answer.get("generation_model") or "none"
        if generation_status == "deepseek_generated":
            st.success(f"DeepSeek generated · model: {model}")
        elif generation_status == "deepseek_called_fallback":
            st.warning(
                "DeepSeek was called, but validation failed; showing the "
                f"evidence-only fallback. Error: {answer.get('generation_error')}"
            )
        else:
            st.info("Evidence-only response; no generation call was required.")
        st.caption(f"Route: {answer['route']} · Generation: {generation_status} · Model: {model}")
        coverage = st.columns(4)
        coverage[0].metric(
            "Reviewed records",
            len(answer.get("experiment_evidence", [])),
        )
        coverage[1].metric(
            "Indexed passages",
            len(answer.get("literature_evidence", [])),
        )
        coverage[2].metric("Evidence traces", len(answer.get("sources", [])))
        coverage[3].metric(
            "Answer status",
            "Insufficient" if answer["insufficient_evidence"] else "Grounded",
        )

        answer_tab, trace_tab = st.tabs(["Evidence-grounded answer", "Evidence trace"])
        with answer_tab:
            missing = str(answer.get("conflicting_or_missing_evidence") or "").strip()
            answer_sections, missing_html, references = build_readable_answer_view(
                str(answer["conclusion"]),
                missing,
                list(answer.get("sources", [])),
            )
            st.markdown("#### Answer")
            for index, section in enumerate(answer_sections):
                anchor = ' id="assistant-answer"' if index == 0 else ""
                if section["title"] != "Answer":
                    st.markdown(f"##### {section['title']}")
                st.markdown(
                    f"<div{anchor}>{section['html']}</div>",
                    unsafe_allow_html=True,
                )
            if missing_html:
                st.markdown("#### Missing or unresolved information")
                with st.container(border=True):
                    st.markdown(missing_html, unsafe_allow_html=True)
            verification = answer.get("suggested_verification", [])
            if verification:
                with st.expander("Suggested verification", expanded=False):
                    for item in verification:
                        st.markdown(f"- {item}")
            if references:
                st.markdown(f"#### References ({len(references)} unique passages)")
                for reference in references:
                    st.markdown(reference_html(reference), unsafe_allow_html=True)
            st.caption(
                "The reading view intentionally omits raw retrieval dumps. Open "
                "Evidence trace for the auditable source-level records."
            )
        with trace_tab:
            if answer["sources"]:
                st.dataframe(
                    [
                        {
                            "source_id": source["source_id"],
                            "title": source["title"],
                            "source_type": source["source_type"],
                            "page": source["page_number"],
                            "entity_or_chunk": source["chunk_id"],
                            "score": source["relevance_score"],
                            "verbatim_quote": source["quote"],
                        }
                        for source in answer["sources"]
                    ],
                    width="stretch",
                    hide_index=True,
                )
                st.caption(
                    "Every row is an auditable entity or chunk trace. The reading view "
                    "groups rows that point to the same source passage."
                )
            else:
                st.info("No source trace was retrieved for this answer.")


def _render_model_card(card: dict[str, Any]) -> None:
    st.markdown(f"#### Model card · {card['model_id']}")
    if (
        card["baseline_outperformed"]
        and card.get("holdout_baseline_outperformed") is not False
        and card.get("meets_mae_threshold") is not False
    ):
        st.success(card["reliability_warning"])
    else:
        st.warning(card["reliability_warning"])

    summary_columns = st.columns(4)
    summary_columns[0].metric("Selected algorithm", card["selected_algorithm"])
    summary_columns[1].metric("Total modeled rows", card["sample_count"])
    summary_columns[2].metric("Scope", card["model_scope"])
    summary_columns[3].metric("Data version", card["data_version"])

    st.markdown("##### Held-out and cross-validation metrics")
    st.dataframe(card["metrics"], width="stretch", hide_index=True)
    if card.get("data_source") == "file_import":
        unit = "mPa·s" if card["target"] == "viscosity_mpas" else "N/15 mm"
        heldout = {metric["algorithm"]: metric["mae"] for metric in card["metrics"]}
        comparison = st.columns(3)
        comparison[0].metric(
            f"Model holdout MAE ({unit})", f"{heldout[card['selected_algorithm']]:g}"
        )
        comparison[1].metric(f"Median baseline MAE ({unit})", f"{heldout['median_baseline']:g}")
        threshold = card.get("max_holdout_mae")
        comparison[2].metric(
            f"Acceptance limit ({unit})", f"{threshold:g}" if threshold is not None else "Unset"
        )
        if threshold is not None:
            outcome = "met" if card["meets_mae_threshold"] else "exceeded"
            st.write(f"The selected model {outcome} the holdout MAE limit.")

    predictions = card["predictions"]
    if predictions:
        actual = [item["actual"] for item in predictions]
        predicted = [item["predicted"] for item in predictions]
        lower = min([*actual, *predicted])
        upper = max([*actual, *predicted])
        charts = st.columns(2)
        actual_figure = go.Figure()
        actual_figure.add_scatter(
            x=actual,
            y=predicted,
            mode="markers",
            text=[item["experiment_id"] for item in predictions],
            name="Held-out experiments",
        )
        actual_figure.add_scatter(
            x=[lower, upper],
            y=[lower, upper],
            mode="lines",
            name="Ideal",
            line={"dash": "dash"},
        )
        actual_figure.update_layout(
            title="Actual vs predicted",
            xaxis_title="Actual",
            yaxis_title="Predicted",
        )
        charts[0].plotly_chart(actual_figure, width="stretch")

        residual_figure = go.Figure(
            go.Scatter(
                x=predicted,
                y=[item["residual"] for item in predictions],
                mode="markers",
                text=[item["experiment_id"] for item in predictions],
            )
        )
        residual_figure.add_hline(y=0, line_dash="dash")
        residual_figure.update_layout(
            title="Residual diagnostics",
            xaxis_title="Predicted",
            yaxis_title="Actual − predicted",
        )
        charts[1].plotly_chart(residual_figure, width="stretch")

    importance = card["feature_importance"][:15]
    if importance:
        importance_figure = go.Figure(
            go.Bar(
                x=[item["importance"] for item in reversed(importance)],
                y=[item["feature"] for item in reversed(importance)],
                orientation="h",
            )
        )
        importance_figure.update_layout(
            title="Feature importance / absolute coefficient",
            xaxis_title="Relative contribution",
            yaxis_title="Transformed feature",
        )
        st.plotly_chart(importance_figure, width="stretch")

    with st.expander("Reproducibility and limitations"):
        if card.get("synthetic_data_warning"):
            st.write(card["synthetic_data_warning"])
        if card.get("data_source") == "file_import":
            st.write("Imported experiments grouped by formulation family")
            st.json(
                {
                    "test_standard": card.get("test_standard"),
                    "substrate_pair": card.get("substrate_pair"),
                    "training_groups": card["training_groups"],
                    "holdout_groups": card["holdout_groups"],
                    "training_experiment_ids": card["training_experiment_ids"],
                    "holdout_experiment_ids": card["holdout_experiment_ids"],
                }
            )
        st.write(f"Missing-value handling: {card['missing_value_strategy']}")
        st.write(f"Artifact: `{card['artifact_path']}`")
        st.write(f"Features: {', '.join(card['feature_names'])}")


def _render_experiment_property_analytics(
    base_url: str,
    backend_available: bool,
    data_source: str,
) -> None:
    if data_source == "file_import":
        st.info(
            "Upload your measurements in Data Ingestion. These statistics cover all "
            "file imports. Choose the experimental batches for training below."
        )
    else:
        st.info("Statistics and model training use the synthetic demonstration experiments.")
    if not backend_available:
        st.info("Start the backend to analyze properties.")
        return

    target_labels = {
        "Dry peel strength (N/15 mm)": "dry_peel_n_15mm",
        "Wet peel strength (N/15 mm)": "wet_peel_n_15mm",
        "Viscosity (mPa·s)": "viscosity_mpas",
    }
    grouping_labels = {
        "Formulation family": "formulation_family",
        "Substrate pair": "substrate_pair",
        "Polyol": "polyol",
        "Diisocyanate": "diisocyanate",
    }
    control_columns = st.columns(3)
    target_label = control_columns[0].selectbox("Target property", target_labels)
    grouping_label = control_columns[1].selectbox("Group comparison", grouping_labels)
    scope_label = control_columns[2].selectbox(
        "Model scope",
        ["Pre-experiment", "Post-characterization"],
        help=(
            "Pre-experiment uses formulation and planned process only. "
            "Post-characterization may additionally use non-target measurements."
        ),
    )
    target = target_labels[target_label]
    group_by = grouping_labels[grouping_label]
    model_scope = "pre_experiment" if scope_label == "Pre-experiment" else "post_characterization"

    try:
        analytics = get_property_analytics(
            base_url,
            target=target,
            group_by=group_by,
            data_source=data_source,
        )
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    statistics = analytics["statistics"]
    metric_columns = st.columns(5)
    metric_columns[0].metric("Available", analytics["available_count"])
    metric_columns[1].metric("Missing", analytics["missing_count"])
    metric_columns[2].metric("Coverage", f"{analytics['coverage_pct']:.1f}%")
    metric_columns[3].metric(
        "Mean",
        f"{statistics['mean']:.3f}" if statistics["mean"] is not None else "—",
    )
    metric_columns[4].metric(
        "Median",
        f"{statistics['median']:.3f}" if statistics["median"] is not None else "—",
    )

    analysis_charts = st.columns(2)
    groups = analytics["grouped_comparisons"]
    group_figure = go.Figure(
        go.Bar(
            x=[item["group"] for item in groups],
            y=[item["mean"] for item in groups],
            error_y={
                "type": "data",
                "array": [item["standard_deviation"] or 0 for item in groups],
            },
            text=[f"n={item['count']}" for item in groups],
        )
    )
    group_figure.update_layout(
        title=f"Mean ± SD by {grouping_label}",
        xaxis_title=grouping_label,
        yaxis_title=target_label,
    )
    analysis_charts[0].plotly_chart(group_figure, width="stretch")

    correlations = analytics["correlations"][:15]
    correlation_figure = go.Figure(
        go.Bar(
            x=[item["coefficient"] for item in reversed(correlations)],
            y=[item["feature"] for item in reversed(correlations)],
            orientation="h",
            customdata=[item["sample_count"] for item in reversed(correlations)],
            hovertemplate="ρ=%{x:.3f}<br>n=%{customdata}<extra></extra>",
        )
    )
    correlation_figure.update_layout(
        title="Spearman correlations",
        xaxis_title="Spearman ρ (association, not causation)",
        yaxis_title="Feature",
    )
    analysis_charts[1].plotly_chart(correlation_figure, width="stretch")
    if analytics.get("synthetic_data_warning"):
        st.caption(analytics["synthetic_data_warning"])

    public_demo = _is_enabled(os.getenv("PUBLIC_DEMO"))
    experiment_ids = None
    max_holdout_mae = None
    if data_source == "file_import" and not public_demo:
        pasted_ids = st.text_area(
            "Measured experiment IDs for training",
            help=(
                "Paste the experiment_id column from your measured batches, one ID per line. "
                "Select at least 20 measured rows across 3 or more formulation families, with "
                "one test method and, for peel strength, one substrate pair."
            ),
        )
        experiment_ids = [line.strip() for line in pasted_ids.splitlines() if line.strip()]
        unit = "mPa·s" if target == "viscosity_mpas" else "N/15 mm"
        max_holdout_mae = st.number_input(
            f"Maximum acceptable holdout MAE ({unit}, optional)",
            min_value=0.0,
            value=None,
            key=f"model-mae-limit-{target}",
        )
        if max_holdout_mae == 0:
            st.warning("Enter a positive error limit or clear the field.")
    if public_demo:
        st.info("Public mode uses reproducible pre-trained baseline models.")
    card_key = f"property-model-card-{data_source}-{target}-{model_scope}"
    picker_key = f"{card_key}-picker"
    if st.button(
        "Train and compare models",
        type="primary",
        disabled=public_demo or experiment_ids == [] or max_holdout_mae == 0,
    ):
        try:
            with st.spinner("Running cross-validation and holdout evaluation…"):
                st.session_state[card_key] = train_property_model(
                    base_url,
                    target=target,
                    model_scope=model_scope,
                    data_source=data_source,
                    experiment_ids=experiment_ids,
                    max_holdout_mae=max_holdout_mae,
                )
                st.session_state[picker_key] = "Current training result"
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))

    try:
        model_inventory = get_models(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        model_inventory = {"items": []}
    options = {
        (
            f"{item['target']} · {item['model_scope']} · "
            f"{item['selected_algorithm']} · {item['created_at']}"
        ): item["model_id"]
        for item in model_inventory["items"]
        if item.get("data_source", "synthetic") == data_source
        and item["target"] == target
        and item["model_scope"] == model_scope
    }
    card = st.session_state.get(card_key)
    if options:
        selected_label = st.selectbox(
            "Open a persisted model card",
            ["Current training result", *options],
            key=picker_key,
        )
        if selected_label != "Current training result":
            try:
                card = get_model_metrics(
                    base_url,
                    options[selected_label],
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))
                card = None

    if card:
        _render_model_card(card)


def _render_formal_property_analytics(
    base_url: str,
    backend_available: bool,
) -> None:
    if not backend_available:
        st.info("Start the backend to analyze formal literature Measurements.")
        return

    try:
        inventory = get_formal_property_options(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    analyzable = [
        item
        for item in inventory["properties"]
        if item["numeric_measurement_count"] > 0 and item["units"]
    ]
    st.caption(
        f"Active formal releases: {inventory['active_release_count']} · "
        f"formal Measurements: {inventory['total_measurement_count']} · "
        f"numeric properties: {len(analyzable)}"
    )
    if not analyzable:
        st.info(
            "No numeric formal Measurements are currently available. "
            "Unresolved and qualitative records remain in their review sidecars."
        )
        return

    property_labels = {
        (
            f"{item['label']} · {item['field_code']} "
            f"({item['numeric_measurement_count']}/{item['total_measurement_count']} numeric)"
        ): item
        for item in analyzable
    }
    controls = st.columns(3)
    selected_property_label = controls[0].selectbox(
        "Formal property",
        list(property_labels),
        key="formal-property-field",
    )
    selected_property = property_labels[selected_property_label]
    selected_unit = controls[1].selectbox(
        "Unit partition",
        selected_property["units"],
        key=f"formal-property-unit-{selected_property['field_code']}",
        help="Different units are analyzed separately and are never silently converted.",
    )
    grouping_labels = {
        "Document": "document_id",
        "Sample": "sample",
        "Test method": "test_method_id",
    }
    grouping_label = controls[2].selectbox(
        "Group comparison",
        list(grouping_labels),
        key="formal-property-grouping",
    )

    try:
        analytics = get_formal_property_analytics(
            base_url,
            field_code=selected_property["field_code"],
            unit=selected_unit,
            group_by=grouping_labels[grouping_label],
        )
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    statistics = analytics["statistics"]
    metrics = st.columns(6)
    metrics[0].metric("Included", analytics["available_count"])
    metrics[1].metric("Non-numeric", analytics["non_numeric_count"])
    metrics[2].metric("Other unit", analytics["other_unit_count"])
    metrics[3].metric("Coverage", f"{analytics['coverage_pct']:.1f}%")
    metrics[4].metric(
        "Mean",
        f"{statistics['mean']:.3g} {selected_unit}" if statistics["mean"] is not None else "—",
    )
    metrics[5].metric(
        "Median",
        f"{statistics['median']:.3g} {selected_unit}" if statistics["median"] is not None else "—",
    )

    charts = st.columns(2)
    groups = analytics["grouped_comparisons"]
    group_figure = go.Figure(
        go.Bar(
            x=[item["group"] for item in groups],
            y=[item["mean"] for item in groups],
            error_y={
                "type": "data",
                "array": [item["standard_deviation"] or 0 for item in groups],
            },
            text=[f"n={item['count']}" for item in groups],
        )
    )
    group_figure.update_layout(
        title=f"Formal mean ± SD by {grouping_label}",
        xaxis_title=grouping_label,
        yaxis_title=f"{analytics['field_label']} [{selected_unit}]",
    )
    charts[0].plotly_chart(group_figure, width="stretch")

    correlations = analytics["correlations"][:15]
    if correlations:
        correlation_figure = go.Figure(
            go.Bar(
                x=[item["coefficient"] for item in reversed(correlations)],
                y=[item["feature"] for item in reversed(correlations)],
                orientation="h",
                customdata=[item["sample_count"] for item in reversed(correlations)],
                hovertemplate="ρ=%{x:.3f}<br>n=%{customdata}<extra></extra>",
            )
        )
        correlation_figure.update_layout(
            title="Cross-property Spearman associations",
            xaxis_title="Spearman ρ (association, not causation)",
            yaxis_title="Formal property and unit",
        )
        charts[1].plotly_chart(correlation_figure, width="stretch")
    else:
        charts[1].info("No cross-property correlation has at least three shared formal Samples.")

    st.markdown("#### Evidence-bound formal Measurements")
    table_rows = []
    for item in analytics["measurements"]:
        table_rows.append(
            {
                "measurement_id": item["measurement_id"],
                "document_id": item["document_id"],
                "sample": item["sample_code"],
                "sample_id": item["sample_id"],
                "test_method_id": item["test_method_id"],
                "value": item["numeric_value"],
                "unit": item["display_unit"],
                "raw_value": str(item["raw_value"]),
                "raw_unit": item["raw_unit"] or "",
                "value_source": item["value_source"],
                "evidence_ids": ", ".join(item["evidence_ids"]),
            }
        )
    st.dataframe(table_rows, width="stretch", hide_index=True)
    st.caption(analytics["disclaimer"])
    st.info(
        "Predictive model training is intentionally disabled for formal literature "
        "until coverage and sample sizes are sufficient. For model training, select "
        "imported experiments or synthetic demonstration data."
    )


def _render_property_analytics(
    base_url: str,
    backend_available: bool,
) -> None:
    st.subheader("Property Analytics")
    source = st.radio(
        "Analytics data source",
        ["Formal reviewed literature", "Imported experiments", "Synthetic demonstration data"],
        horizontal=True,
        key="property-analytics-source",
    )
    if source == "Formal reviewed literature":
        st.info(
            "Source of truth: active formal Literature V2 release/entity data. "
            "Qualitative, unresolved, and unit-incompatible values remain explicit."
        )
        _render_formal_property_analytics(base_url, backend_available)
        return
    data_source = "file_import" if source == "Imported experiments" else "synthetic"
    _render_experiment_property_analytics(base_url, backend_available, data_source)


def _render_recommendation_candidate(candidate: dict[str, Any]) -> None:
    st.markdown(f"#### {candidate['candidate_id']} · {candidate['substrate_pair']}")
    metrics = st.columns(5)
    metrics[0].metric("Combined score", f"{candidate['combined_score']:.3f}")
    metrics[1].metric(
        "Dry peel",
        f"{candidate['predicted_dry_peel']['value']:.2f} ± "
        f"{candidate['predicted_dry_peel']['uncertainty']:.2f}",
    )
    metrics[2].metric(
        "Wet peel",
        f"{candidate['predicted_wet_peel']['value']:.2f} ± "
        f"{candidate['predicted_wet_peel']['uncertainty']:.2f}",
    )
    metrics[3].metric(
        "Viscosity",
        f"{candidate['predicted_viscosity']['value']:.0f} ± "
        f"{candidate['predicted_viscosity']['uncertainty']:.0f}",
    )
    metrics[4].metric("OOD score", f"{candidate['out_of_distribution_score']:.3f}")

    details = st.columns(2)
    with details[0]:
        st.markdown("##### Formulation variables")
        st.dataframe(
            [
                {"variable": key, "value": str(value)}
                for key, value in candidate["formulation_variables"].items()
            ],
            width="stretch",
            hide_index=True,
        )
    with details[1]:
        st.markdown("##### Process variables")
        st.dataframe(
            [
                {"variable": key, "value": str(value)}
                for key, value in candidate["process_variables"].items()
            ],
            width="stretch",
            hide_index=True,
        )

    st.markdown("##### Nearest historical experiments")
    st.dataframe(
        candidate["nearest_historical_experiments"],
        width="stretch",
        hide_index=True,
    )
    for risk in candidate["risk_flags"]:
        st.warning(risk)
    with st.expander("Evidence, assumptions, and validation plan"):
        st.markdown("**Main evidence**")
        for item in candidate["main_evidence"]:
            st.write(f"- {item}")
        st.markdown("**Major assumptions**")
        for item in candidate["major_assumptions"]:
            st.write(f"- {item}")
        st.markdown("**Recommended validation tests**")
        for item in candidate["recommended_validation_tests"]:
            st.write(f"- {item}")


def _render_literature_baseline_candidate(candidate: dict[str, Any]) -> None:
    st.markdown(f"### {candidate['candidate_id']} · {candidate['sample_code']}")
    st.caption(
        f"{candidate['document_id']} · {candidate['sample_id']} · target "
        f"{candidate['target_substrate_pair']}"
    )
    metrics = st.columns(5)
    metrics[0].metric("Readiness", f"{candidate['readiness_score']:.0%}")
    metrics[1].metric("Formulation", len(candidate["formulation_facts"]))
    metrics[2].metric("Procedures", len(candidate["procedure_steps"]))
    metrics[3].metric("Methods", len(candidate["test_methods"]))
    metrics[4].metric("Measurements", len(candidate["measurements"]))
    st.write(candidate["proposed_use"])
    if candidate["missing_statuses"]:
        st.warning("Missing formal data: " + ", ".join(candidate["missing_statuses"]))
    for risk in candidate["risk_flags"]:
        st.warning(risk)
    with st.expander("Formal entities and verbatim evidence"):
        sections = (
            ("FormulationFacts", "formulation_facts"),
            ("ProcedureSteps", "procedure_steps"),
            ("TestMethods", "test_methods"),
            ("Measurements", "measurements"),
        )
        for title, key in sections:
            st.markdown(f"**{title} ({len(candidate[key])})**")
            if candidate[key]:
                st.dataframe(
                    _formal_entity_rows(candidate[key]),
                    width="stretch",
                    hide_index=True,
                )
        canonical_count = len(candidate["evidence"])
        raw_count = candidate.get("raw_evidence_anchor_count", canonical_count)
        aliases_folded = candidate.get("evidence_aliases_folded", 0)
        st.markdown(f"**Evidence ({canonical_count} unique locators · {raw_count} raw anchors)**")
        if aliases_folded:
            st.caption(
                f"Folded {aliases_folded} same-locator evidence aliases. The canonical "
                "row retains every original Evidence ID for audit."
            )
        evidence_rows = [
            {
                "evidence_id": item["evidence_id"],
                "alias_count": len(item.get("alias_evidence_ids", [])),
                "alias_evidence_ids": ", ".join(item.get("alias_evidence_ids", [])),
                "page_number": item.get("page_number"),
                "table_id": item.get("table_id"),
                "cell_ref": item.get("cell_ref"),
                "source_quote": item["source_quote"],
            }
            for item in candidate["evidence"]
        ]
        st.dataframe(evidence_rows, width="stretch", hide_index=True)


def _render_literature_next_experiment_designer(base_url: str) -> None:
    st.info(
        "Design basis: active formal release/entity data. Results are auditable "
        "literature baselines; missing formulation, procedure, method, or Measurement "
        "fields remain explicitly missing."
    )
    try:
        form_options = get_literature_baseline_options(base_url)
    except httpx.HTTPError:
        form_options = {
            "substrate_options": [
                "PVC",
                "textile",
                "PET",
                "leather",
                "wood",
                "steel",
                "aluminum",
                "glass",
            ],
            "search_suggestions": [],
        }
    substrate_options = form_options["substrate_options"]
    suggestions = form_options["search_suggestions"]
    all_samples_label = "All formal Samples"
    suggestion_labels = [all_samples_label] + [item["label"] for item in suggestions]
    query_by_label = {item["label"]: item["query"] for item in suggestions}
    with st.form("literature_baseline_designer"):
        columns = st.columns(2)
        substrate_a = columns[0].selectbox(
            "Target substrate A",
            substrate_options,
            index=substrate_options.index("PVC") if "PVC" in substrate_options else 0,
            accept_new_options=True,
            placeholder="Choose or type a substrate",
            help=(
                "Suggestions combine substrates observed in formal TestMethods with "
                "common laboratory substrates."
            ),
            key="literature_target_substrate_a_v2",
        )
        substrate_b = columns[1].selectbox(
            "Target substrate B",
            substrate_options,
            index=(
                substrate_options.index("textile")
                if "textile" in substrate_options
                else min(1, len(substrate_options) - 1)
            ),
            accept_new_options=True,
            placeholder="Choose or type a substrate",
            help=(
                "Choose a hint or enter a custom target material; custom values are "
                "never treated as reported literature facts."
            ),
            key="literature_target_substrate_b_v2",
        )
        sample_selection = st.selectbox(
            "Optional Sample or document search",
            suggestion_labels,
            index=0,
            accept_new_options=True,
            filter_mode="fuzzy",
            placeholder="Choose or type a Sample/document query",
            help=(
                "Select a formal Sample or document, or type a Sample code, Sample ID, "
                "role, or document ID."
            ),
            key="literature_sample_document_search_v2",
        )
        require_measurement = st.checkbox(
            "Require at least one formal Measurement",
            value=True,
        )
        submitted = st.form_submit_button(
            "Find three evidence-backed starting points",
            type="primary",
        )
    if submitted:
        st.session_state.pop("literature_recommendation_result", None)
        normalized_substrate_a = str(substrate_a or "").strip()
        normalized_substrate_b = str(substrate_b or "").strip()
        if not normalized_substrate_a or not normalized_substrate_b:
            st.error("Please choose or type both target substrates before searching.")
            return
        sample_query = query_by_label.get(
            str(sample_selection),
            "" if sample_selection == all_samples_label else str(sample_selection or ""),
        )
        try:
            with st.spinner("Ranking formal Samples and resolving evidence…"):
                st.session_state["literature_recommendation_result"] = (
                    generate_literature_baselines(
                        base_url,
                        {
                            "substrate_a": normalized_substrate_a,
                            "substrate_b": normalized_substrate_b,
                            "sample_query": sample_query.strip() or None,
                            "require_measurement": require_measurement,
                            "limit": 3,
                        },
                    )
                )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
    result = st.session_state.get("literature_recommendation_result")
    if not result:
        return
    st.warning(result["disclaimer"])
    st.caption(
        f"Active formal Samples: {result['active_sample_count']} · "
        f"eligible: {result['eligible_sample_count']} · {result['search_method']}"
    )
    if not result["candidates"]:
        st.info("No formal Sample matches the selected evidence requirements.")
        return
    for candidate in result["candidates"]:
        _render_literature_baseline_candidate(candidate)
        st.divider()


def _render_synthetic_next_experiment_designer(
    base_url: str,
    backend_available: bool,
) -> None:
    st.info(
        "Model basis: synthetic demonstration experiments only. Formal reviewed "
        "literature and legacy sparse projections are not used to train or rank these "
        "candidates."
    )
    if not backend_available:
        st.info("Start the backend to generate candidates.")
        return
    try:
        options = get_experiment_filter_options(base_url, source_type="synthetic")
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    substrates = options["substrates"]
    input_columns = st.columns(2)
    substrate_a = input_columns[0].selectbox(
        "Target substrate A",
        substrates,
        index=substrates.index("PVC") if "PVC" in substrates else 0,
    )
    substrate_b = input_columns[1].selectbox(
        "Target substrate B",
        substrates,
        index=substrates.index("textile") if "textile" in substrates else 0,
    )
    approved_polyols = st.multiselect(
        "Approved polyols",
        options["polyols"],
        default=options["polyols"],
    )
    approved_diisocyanates = st.multiselect(
        "Approved diisocyanates",
        options["diisocyanates"],
        default=options["diisocyanates"],
    )

    objectives = st.columns(3)
    minimum_dry = objectives[0].number_input(
        "Minimum dry peel (N/15 mm)",
        min_value=0.0,
        value=4.5,
        step=0.1,
    )
    minimum_wet = objectives[1].number_input(
        "Minimum wet peel (N/15 mm)",
        min_value=0.0,
        value=2.5,
        step=0.1,
    )
    minimum_solid = objectives[2].number_input(
        "Minimum estimated solids (%)",
        min_value=0.0,
        max_value=95.0,
        value=35.0,
        step=1.0,
    )
    viscosity_columns = st.columns(2)
    viscosity_min = viscosity_columns[0].number_input(
        "Minimum viscosity (mPa·s)",
        min_value=0.0,
        value=500.0,
        step=100.0,
    )
    viscosity_max = viscosity_columns[1].number_input(
        "Maximum viscosity (mPa·s)",
        min_value=0.0,
        value=5000.0,
        step=100.0,
    )
    allow_crosslinker = st.checkbox("Allow a crosslinker", value=False)

    with st.expander("Approved variable ranges"):
        nco_range = st.slider(
            "NCO/OH ratio",
            min_value=0.8,
            max_value=2.2,
            value=(1.15, 1.85),
            step=0.01,
        )
        neutralization_range = st.slider(
            "Neutralization degree (%)",
            min_value=40.0,
            max_value=120.0,
            value=(85.0, 105.0),
            step=1.0,
        )
        drying_range = st.slider(
            "Drying temperature (°C)",
            min_value=20.0,
            max_value=150.0,
            value=(55.0, 90.0),
            step=1.0,
        )
        activation_range = st.slider(
            "Activation temperature (°C)",
            min_value=20.0,
            max_value=130.0,
            value=(60.0, 105.0),
            step=1.0,
        )
        pressure_range = st.slider(
            "Bonding pressure (MPa)",
            min_value=0.05,
            max_value=2.0,
            value=(0.15, 0.55),
            step=0.05,
        )
        crosslinker_range = (
            st.slider(
                "Crosslinker (wt%)",
                min_value=0.0,
                max_value=10.0,
                value=(0.0, 3.0),
                step=0.1,
            )
            if allow_crosslinker
            else (0.0, 0.0)
        )

    if st.button("Generate three candidates", type="primary"):
        if not approved_polyols or not approved_diisocyanates:
            st.error("Select at least one approved polyol and diisocyanate.")
        else:
            request = {
                "substrate_a": substrate_a,
                "substrate_b": substrate_b,
                "minimum_dry_peel_n_15mm": minimum_dry,
                "minimum_wet_peel_n_15mm": minimum_wet,
                "viscosity_min_mpas": viscosity_min,
                "viscosity_max_mpas": viscosity_max,
                "minimum_solid_content_pct": minimum_solid,
                "approved_polyols": approved_polyols,
                "approved_diisocyanates": approved_diisocyanates,
                "allow_crosslinker": allow_crosslinker,
                "candidate_pool_size": 1000,
                "variable_ranges": [
                    {
                        "feature": feature,
                        "minimum": bounds[0],
                        "maximum": bounds[1],
                    }
                    for feature, bounds in {
                        "nco_oh_ratio": nco_range,
                        "neutralization_degree_pct": neutralization_range,
                        "drying_temperature_c": drying_range,
                        "activation_temperature_c": activation_range,
                        "bonding_pressure_mpa": pressure_range,
                        "crosslinker_wt_pct": crosslinker_range,
                    }.items()
                ],
            }
            try:
                with st.spinner("Sampling, checking constraints, predicting, and ranking…"):
                    st.session_state["recommendation_result"] = generate_recommendations(
                        base_url, request
                    )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

    result = st.session_state.get("recommendation_result")
    if result:
        st.error(result["disclaimer"])
        st.caption(
            f"Training source: {result['training_data_source']} "
            f"({result['historical_experiment_count']} experiments) · "
            f"Generated {result['generated_candidates']} · "
            f"valid {result['valid_candidates']} · {result['search_method']}"
        )
        for candidate in result["selected_candidates"]:
            _render_recommendation_candidate(candidate)
            st.divider()


def _render_next_experiment_designer(
    base_url: str,
    backend_available: bool,
) -> None:
    st.subheader("Next Experiment Designer")
    st.write(
        "Use formal reviewed literature as the default evidence base, or switch "
        "explicitly to the synthetic model demonstration."
    )
    source = st.radio(
        "Design data source",
        ["Formal reviewed literature", "Synthetic demonstration model"],
        horizontal=True,
    )
    if not backend_available:
        st.info("Start the backend to generate candidates.")
        return
    if source == "Formal reviewed literature":
        _render_literature_next_experiment_designer(base_url)
    else:
        _render_synthetic_next_experiment_designer(base_url, backend_available)


def _render_report_center(base_url: str, backend_available: bool) -> None:
    st.subheader("Report Center")
    st.write(
        "Generate immutable Markdown reports that label observations, model evidence, "
        "hypotheses, source references, and responsible-use limitations."
    )
    if not backend_available:
        st.info("Start the backend to generate reports.")
        return

    report_types = {
        "Experiment comparison": "experiment_comparison",
        "Formulation optimization": "formulation_optimization",
        "Failure analysis": "failure_analysis",
        "Project progress": "project_progress",
    }
    report_label = st.selectbox("Report type", report_types)
    report_type = report_types[report_label]
    custom_title = st.text_input("Optional report title")

    try:
        experiment_response = search_experiments(
            base_url,
            {"limit": 500, "offset": 0},
        )
        model_response = get_models(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    experiment_options = [item["experiment_id"] for item in experiment_response["items"]]
    selected_experiments: list[str] = []
    if report_type in {
        "experiment_comparison",
        "failure_analysis",
        "formulation_optimization",
    }:
        default_count = 3 if report_type != "formulation_optimization" else 0
        selected_experiments = st.multiselect(
            "Experiments",
            experiment_options,
            default=experiment_options[:default_count],
            max_selections=10,
        )

    model_options = [item["model_id"] for item in model_response["items"]]
    selected_models: list[str] = []
    if report_type == "formulation_optimization":
        selected_models = st.multiselect(
            "Model cards",
            model_options,
            default=model_options[:3],
            max_selections=10,
        )
        recommendation_available = "recommendation_result" in st.session_state
        include_recommendation = st.checkbox(
            "Include current Next Experiment Designer result",
            value=recommendation_available,
            disabled=not recommendation_available,
        )
    else:
        include_recommendation = False

    if st.button("Generate Markdown report", type="primary"):
        request: dict[str, Any] = {
            "report_type": report_type,
            "title": custom_title or None,
            "experiment_ids": selected_experiments,
            "model_ids": selected_models,
        }
        if include_recommendation:
            request["recommendation"] = st.session_state["recommendation_result"]
        try:
            st.session_state["report_result"] = generate_report(base_url, request)
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))

    try:
        inventory = get_reports(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        inventory = {"items": []}
    if inventory["items"]:
        inventory_options = {
            f"{item['title']} · {item['created_at']}": item["report_id"]
            for item in inventory["items"]
        }
        selected = st.selectbox(
            "Open a persisted report",
            ["Current report", *inventory_options],
        )
        if selected != "Current report":
            try:
                st.session_state["report_result"] = get_report(
                    base_url,
                    inventory_options[selected],
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

    report = st.session_state.get("report_result")
    if report:
        st.markdown(f"#### {report['title']}")
        st.caption(
            f"{report['report_id']} · {report['created_at']} · "
            f"{len(report['source_references'])} source references"
        )
        st.download_button(
            "Download Markdown",
            data=report["markdown_content"],
            file_name=f"{report['report_id']}.md",
            mime="text/markdown",
        )
        with st.container(border=True):
            st.markdown(report["markdown_content"])


def _render_literature_workspace(
    base_url: str,
    backend_available: bool,
    runtime_health: dict[str, Any],
) -> None:
    """Upload, execute, monitor, search, and analyze Literature V2 packages."""

    generation_ready = bool(runtime_health.get("generation_ready"))
    real_api_enabled = bool(runtime_health.get("real_api_enabled"))
    st.subheader("Literature extraction workspace")
    st.write(
        "Upload a native-text journal article, patent, or thesis. DeepSeek runs use a "
        "task-sized cumulative budget by default; continuous execution can be enabled "
        "explicitly. OCR-required files fail closed."
    )
    upload, jobs, batches, review, catalog = st.tabs(
        ["Upload & run", "Jobs", "Batches", "AI/human review & release", "Search & analytics"]
    )

    with upload:
        source = st.file_uploader(
            "Literature source",
            type=["pdf", "docx", "txt", "md"],
            key="literature_source_upload",
            disabled=not backend_available,
        )
        metadata_columns = st.columns(3)
        document_type = metadata_columns[0].selectbox(
            "Document type",
            ["journal_article", "patent", "master_thesis", "doctoral_thesis"],
        )
        language = metadata_columns[1].selectbox("Language", ["zh", "en", "mixed", "unknown"])
        index_for_rag = metadata_columns[2].checkbox("Index for RAG", value=True)
        default_title = Path(source.name).stem if source is not None else ""
        title = st.text_input("Title", value=default_title, key=f"lit_title_{default_title}")
        rights_confirmed = st.checkbox(
            "I confirm this source may be processed for this research workspace.",
            value=False,
        )
        if st.button(
            "Register and run native-text preflight",
            type="primary",
            disabled=source is None or not backend_available or not rights_confirmed,
        ):
            assert source is not None
            try:
                created = _run_ingestion_operation(
                    running_label="Registering literature source…",
                    backend_step=(
                        "Running native-text preflight and updating the RAG index"
                        if index_for_rag
                        else "Running native-text preflight"
                    ),
                    completed_label="Native-text preflight complete",
                    operation=lambda: create_literature_job(
                        base_url,
                        filename=source.name,
                        content=source.getvalue(),
                        title=title or Path(source.name).stem,
                        document_type=document_type,
                        language=language,
                        rights_confirmed=rights_confirmed,
                        index_for_rag=index_for_rag,
                    ),
                )
                selected_job = created
                try:
                    inventory = get_literature_jobs(base_url).get("items") or []
                    selected_job = prefer_authoritative_source_job(created, inventory)
                except httpx.HTTPError:
                    pass
                if selected_job.get("job_id") != created.get("job_id"):
                    st.info(
                        f"Reattached to active job {selected_job['job_id']} instead of "
                        f"historical empty queue {created['job_id']}."
                    )
                created = selected_job
                st.session_state["active_literature_job"] = created
                disposition = str(created.get("registration_disposition") or "new")
                if disposition == "reused_existing_source":
                    st.info(
                        f"This exact source is already registered. Reattached to existing "
                        f"job {created['job_id']} without creating duplicate work. Its "
                        "original frozen document metadata is preserved."
                    )
                elif disposition == "resumed_existing_source":
                    st.success(
                        f"This exact source is already registered. Job {created['job_id']} "
                        "was resumed from its persisted checkpoints."
                    )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

        active: dict[str, Any] | None = st.session_state.get("active_literature_job")
        if active:
            if active.get("status") in {"queued", "failed", "paused_for_budget"}:
                try:
                    inventory = get_literature_jobs(base_url).get("items") or []
                    preferred = prefer_authoritative_source_job(active, inventory)
                except httpx.HTTPError:
                    preferred = active
                if preferred.get("job_id") != active.get("job_id"):
                    st.info(
                        f"Reattached to checkpoint owner {preferred['job_id']}; historical "
                        f"shadow job {active['job_id']} remains inactive lineage."
                    )
                    active = preferred
                    st.session_state["active_literature_job"] = active
            if active["status"] in {"queued", "running"}:
                _render_live_literature_progress(base_url, active["job_id"])
            else:
                _render_literature_job_summary(active)
                if active.get("target_stage"):
                    _render_literature_progress_panel(active)
                    _render_literature_next_steps(
                        base_url,
                        active,
                        rerun_controls_available=True,
                        key_scope="upload_next_step",
                    )
            if active["status"] in {
                "ready",
                "failed",
                "paused_for_budget",
                "completed",
                "completed_with_issues",
            }:
                run_columns = st.columns(3)
                mode_key = f"lit_mode_{active['job_id']}"
                if mode_key not in st.session_state:
                    previous_mode = str(active.get("execution_mode") or "")
                    st.session_state[mode_key] = (
                        "deepseek"
                        if previous_mode in {"mock-local", "deepseek"}
                        else literature_default_execution_mode(
                            generation_ready=generation_ready,
                            real_api_enabled=real_api_enabled,
                        )
                    )
                mode = run_columns[0].selectbox(
                    "Execution mode",
                    ["mock-local", "deepseek"],
                    key=mode_key,
                )
                target_options = literature_target_stage_options(mode)
                target_key = f"lit_target_{active['job_id']}"
                if st.session_state.get(target_key) not in {None, *target_options}:
                    st.session_state.pop(target_key)
                target = run_columns[1].selectbox(
                    "Stop after",
                    target_options,
                    index=target_options.index(literature_default_target_stage(mode)),
                    key=target_key,
                )
                confirm_real = run_columns[2].checkbox(
                    "Confirm billed DeepSeek run",
                    disabled=mode != "deepseek",
                    key=f"lit_confirm_{active['job_id']}",
                )
                confirm_pipeline_ai = False
                pipeline_ai_confidence = 0.8
                enforce_cumulative_budget = True
                if target == "stage4b_ai":
                    confirm_pipeline_ai = st.checkbox(
                        "Delegate final evidence-bound review to AI; "
                        "uncertain rows stay unresolved.",
                        disabled=mode != "deepseek",
                        key=f"lit_pipeline_ai_delegate_{active['job_id']}",
                    )
                    pipeline_ai_confidence = float(
                        st.number_input(
                            "Pipeline AI final minimum confidence",
                            min_value=0.5,
                            max_value=1.0,
                            value=0.8,
                            step=0.05,
                            key=f"lit_pipeline_ai_confidence_{active['job_id']}",
                        )
                    )
                budget: dict[str, int] | None = None
                budget_estimate_error: str | None = None
                if mode == "deepseek":
                    continue_without_cumulative_ceiling = st.checkbox(
                        "Continue without a project cumulative calls/token ceiling",
                        value=False,
                        help=(
                            "The application will continue recording usage but will not pause "
                            "when its task-level cumulative calls, input-token, or output-token "
                            "estimate is reached. DeepSeek per-request context/output limits, "
                            "rate limits, account balance, and actual charges still apply."
                        ),
                        key=f"lit_unbounded_budget_{active['job_id']}_{target}",
                    )
                    enforce_cumulative_budget = not continue_without_cumulative_ceiling
                    if st.button(
                        "Ask DeepSeek to estimate this document",
                        disabled=not confirm_real,
                        key=f"lit_assess_budget_{active['job_id']}_{target}",
                        help=(
                            "Sends a limited sample of extracted pages and tables. "
                            "This request may be billed; its result is cached for current progress."
                        ),
                    ):
                        try:
                            with st.spinner("Assessing document information density..."):
                                assess_literature_budget_with_deepseek(
                                    base_url,
                                    job_id=active["job_id"],
                                    target_stage=target,
                                )
                        except httpx.HTTPError as exc:
                            st.error(
                                f"DeepSeek budget assessment failed: {_http_error_message(exc)}"
                            )
                    try:
                        estimate = get_literature_budget_estimate(
                            base_url,
                            job_id=active["job_id"],
                            target_stage=target,
                        )
                    except httpx.HTTPError as exc:
                        estimate = None
                        budget_estimate_error = _http_error_message(exc)
                        st.error(
                            "The task budget could not be calculated. Starting a billed "
                            f"run is disabled. {budget_estimate_error}"
                        )
                    if estimate is not None:
                        recommended = dict(estimate["recommended_cumulative_budget"])
                        minimum = dict(estimate["minimum_cumulative_budget"])
                        current_usage = dict(estimate.get("current_usage") or {})
                        if estimate.get("estimation_source") == "deepseek":
                            judged = estimate["deepseek_estimated_remaining_budget"]
                            st.caption(
                                "DeepSeek estimated remaining: "
                                f"{judged['max_billable_calls']:,} calls / "
                                f"{judged['max_input_tokens']:,} input / "
                                f"{judged['max_output_tokens']:,} output. "
                                "Default ceiling allows twice this remaining estimate, "
                                "plus usage already spent."
                            )
                            st.caption(estimate.get("information_assessment") or "")
                        else:
                            st.caption(
                                "Task-graph estimate. DeepSeek has not assessed the article sample."
                            )
                        budget_label = (
                            "Planning estimate (not used as a stop limit)"
                            if continue_without_cumulative_ceiling
                            else "Task-sized cumulative ceiling"
                        )
                        st.info(
                            f"{budget_label} · "
                            f"{recommended['max_billable_calls']:,} calls · "
                            f"{recommended['max_input_tokens']:,} input tokens · "
                            f"{recommended['max_output_tokens']:,} output tokens. "
                            "Only actual provider usage is billed."
                        )
                        with st.expander("Budget calculation", expanded=False):
                            budget_metrics = st.columns(4)
                            budget_metrics[0].metric(
                                "Remaining semantic units",
                                int(estimate.get("remaining_semantic_units", 0)),
                            )
                            budget_metrics[1].metric(
                                "Structured repair reserve",
                                int(estimate.get("structured_repair_reserve", 0)),
                            )
                            budget_metrics[2].metric(
                                "Transport retry reserve",
                                int(estimate.get("transport_retry_reserve", 0)),
                            )
                            budget_metrics[3].metric(
                                "Calls already used",
                                int(current_usage.get("billable_calls", 0)),
                            )
                            stage_rows = [
                                {
                                    "stage": row["stage"],
                                    "remaining requests": row["remaining_provider_units"],
                                    "estimated input": row["estimated_input_tokens"],
                                    "output ceiling": row["configured_output_ceiling"],
                                    "basis": row["basis"],
                                }
                                for row in estimate.get("stage_estimates") or []
                            ]
                            if stage_rows:
                                st.dataframe(stage_rows, use_container_width=True, hide_index=True)
                            else:
                                st.success("No remaining provider requests are projected.")
                            st.caption(
                                "Minimum cumulative ceiling: "
                                f"{minimum['max_billable_calls']:,} calls / "
                                f"{minimum['max_input_tokens']:,} input / "
                                f"{minimum['max_output_tokens']:,} output. "
                                "The recommendation adds bounded repair, retry, and token "
                                "headroom without changing the task scope."
                            )
                        customize_budget = False
                        if not continue_without_cumulative_ceiling:
                            customize_budget = st.checkbox(
                                "Customize task budget ceiling",
                                key=f"lit_customize_budget_{active['job_id']}_{target}",
                            )
                        if customize_budget:
                            budget_columns = st.columns(3)
                            budget = {
                                "max_billable_calls": int(
                                    budget_columns[0].number_input(
                                        "Max cumulative calls",
                                        min_value=int(minimum["max_billable_calls"]),
                                        value=int(recommended["max_billable_calls"]),
                                        step=1,
                                        key=f"lit_budget_calls_{active['job_id']}_{target}",
                                    )
                                ),
                                "max_input_tokens": int(
                                    budget_columns[1].number_input(
                                        "Max cumulative input tokens",
                                        min_value=int(minimum["max_input_tokens"]),
                                        value=int(recommended["max_input_tokens"]),
                                        step=10_000,
                                        key=f"lit_budget_input_{active['job_id']}_{target}",
                                    )
                                ),
                                "max_output_tokens": int(
                                    budget_columns[2].number_input(
                                        "Max cumulative output tokens",
                                        min_value=int(minimum["max_output_tokens"]),
                                        value=int(recommended["max_output_tokens"]),
                                        step=10_000,
                                        key=f"lit_budget_output_{active['job_id']}_{target}",
                                    )
                                ),
                            }
                        else:
                            budget = {key: int(value) for key, value in recommended.items()}
                start_blockers = literature_start_blockers(
                    mode=mode,
                    target_stage=target,
                    generation_ready=generation_ready,
                    real_api_enabled=real_api_enabled,
                    confirm_real_api=confirm_real,
                    confirm_ai_final_review=confirm_pipeline_ai,
                )
                if mode == "deepseek" and budget_estimate_error:
                    start_blockers.append("A task-sized budget estimate is required.")
                if start_blockers:
                    st.caption(" ".join(start_blockers))
                if st.button(
                    (
                        "Run this document with DeepSeek"
                        if active.get("execution_mode") == "mock-local" and mode == "deepseek"
                        else "Start pipeline"
                    ),
                    type="primary",
                    disabled=bool(start_blockers),
                ):
                    try:
                        queued = _run_ingestion_operation(
                            running_label="Starting literature pipeline…",
                            backend_step="Validating the execution contract and queuing the job",
                            completed_label="Literature pipeline queued",
                            operation=lambda: start_literature_job(
                                base_url,
                                job_id=active["job_id"],
                                mode=mode,
                                target_stage=target,
                                confirm_real_api=confirm_real,
                                confirm_ai_final_review=confirm_pipeline_ai,
                                enforce_cumulative_budget=enforce_cumulative_budget,
                                ai_final_minimum_confidence=pipeline_ai_confidence,
                                budget=budget,
                            ),
                        )
                        st.session_state["active_literature_job"] = queued
                        st.rerun()
                    except httpx.HTTPError as exc:
                        st.error(_http_error_message(exc))

    with jobs:
        if st.button("Refresh jobs", disabled=not backend_available):
            st.session_state.pop("literature_jobs", None)
        try:
            inventory = get_literature_jobs(base_url) if backend_available else {"items": []}
            st.session_state["literature_jobs"] = inventory
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            inventory = st.session_state.get("literature_jobs", {"items": []})
        raw_job_items = inventory.get("items", [])
        job_items = authoritative_source_jobs(raw_job_items)
        if not job_items:
            st.info("No literature jobs have been registered yet.")
        else:
            shadow_count = len(raw_job_items) - len(job_items)
            if shadow_count:
                st.caption(
                    f"Showing {len(job_items)} authoritative source jobs; "
                    f"{shadow_count} historical shadow record(s) remain audit lineage."
                )
            st.dataframe(
                [
                    {
                        "job_id": item["job_id"],
                        "document_id": item["document_id"],
                        "title": item["title"],
                        "type": item["document_type"],
                        "status": _literature_job_display_status(item),
                        "target": item.get("target_stage"),
                        "calls": item.get("usage", {}).get("billable_calls", 0),
                        "input_tokens": item.get("usage", {}).get("input_tokens", 0),
                        "updated_at": item["updated_at"],
                    }
                    for item in job_items
                ],
                width="stretch",
                hide_index=True,
            )
            selected_job = st.selectbox(
                "Job detail",
                [item["job_id"] for item in job_items],
                format_func=lambda value: next(
                    f"{item['document_id']} · {_literature_job_display_status(item)}"
                    for item in job_items
                    if item["job_id"] == value
                ),
            )
            try:
                detail = get_literature_job(base_url, selected_job)
                if detail.get("target_stage"):
                    _render_literature_progress_panel(detail)
                    _render_literature_next_steps(
                        base_url,
                        detail,
                        key_scope="jobs_next_step",
                    )
                with st.expander("Technical job details"):
                    st.json(detail)
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

    with batches:
        st.caption(
            "Batch jobs run sequentially, keep per-document checkpoints, and continue after "
            "ordinary document failures. DeepSeek batches require frozen per-document and "
            "aggregate budgets."
        )
        try:
            batch_jobs = get_literature_jobs(base_url) if backend_available else {"items": []}
            batch_inventory = (
                get_literature_batches(base_url) if backend_available else {"items": []}
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            batch_jobs = {"items": []}
            batch_inventory = {"items": []}
        eligible = [item for item in batch_jobs.get("items", []) if item["status"] == "ready"]
        selected = st.multiselect(
            "Ready documents",
            [item["job_id"] for item in eligible],
            format_func=lambda value: next(
                f"{item['document_id']} · {item['title']}"
                for item in eligible
                if item["job_id"] == value
            ),
        )
        controls = st.columns(3)
        batch_modes = ["mock-local", "deepseek"]
        batch_mode = controls[0].selectbox(
            "Batch mode",
            batch_modes,
            index=batch_modes.index(
                literature_default_execution_mode(
                    generation_ready=generation_ready,
                    real_api_enabled=real_api_enabled,
                )
            ),
            key="literature_batch_mode",
        )
        batch_target_options = literature_target_stage_options(batch_mode)
        batch_target_key = "literature_batch_target"
        if st.session_state.get(batch_target_key) not in {
            None,
            *batch_target_options,
        }:
            st.session_state.pop(batch_target_key)
        batch_target = controls[1].selectbox(
            "Batch target",
            batch_target_options,
            index=batch_target_options.index(literature_default_target_stage(batch_mode)),
            key=batch_target_key,
        )
        confirm_batch = controls[2].checkbox(
            "Confirm billed batch",
            disabled=batch_mode != "deepseek",
            key="literature_batch_confirm",
        )
        confirm_batch_ai = False
        batch_ai_confidence = 0.8
        if batch_target == "stage4b_ai":
            confirm_batch_ai = st.checkbox(
                "Delegate each document's final evidence review to AI",
                disabled=batch_mode != "deepseek",
                key="literature_batch_ai_delegate",
            )
            batch_ai_confidence = float(
                st.number_input(
                    "Batch AI final minimum confidence",
                    min_value=0.5,
                    max_value=1.0,
                    value=0.8,
                    step=0.05,
                    key="literature_batch_ai_confidence",
                )
            )
        aggregate_budget = None
        document_budgets: dict[str, dict[str, int]] = {}
        enforce_batch_cumulative_budget = True
        batch_budget_error: str | None = None
        if batch_mode == "deepseek":
            continue_batch_without_cumulative_ceiling = st.checkbox(
                "Continue the batch without project cumulative calls/token ceilings",
                value=False,
                help=(
                    "Usage remains recorded and billed. Provider per-request limits, rate "
                    "limits, account balance, and the frozen batch scope still apply."
                ),
                key="literature_batch_unbounded_budget",
            )
            enforce_batch_cumulative_budget = not continue_batch_without_cumulative_ceiling
            if st.button(
                "Ask DeepSeek to estimate selected documents",
                disabled=not selected or not confirm_batch,
                help=(
                    "One potentially billed assessment per document; unchanged results are cached."
                ),
            ):
                with st.spinner("Assessing selected documents..."):
                    for job_id in selected:
                        try:
                            assess_literature_budget_with_deepseek(
                                base_url, job_id=job_id, target_stage=batch_target
                            )
                        except httpx.HTTPError as exc:
                            batch_budget_error = _http_error_message(exc)
                            break
            budget_rows = []
            if batch_budget_error is None:
                for job_id in selected:
                    try:
                        estimate = get_literature_budget_estimate(
                            base_url, job_id=job_id, target_stage=batch_target
                        )
                    except httpx.HTTPError as exc:
                        batch_budget_error = _http_error_message(exc)
                        break
                    budget = {
                        key: int(value)
                        for key, value in estimate["recommended_cumulative_budget"].items()
                    }
                    document_budgets[job_id] = budget
                    budget_rows.append(
                        {
                            "document": job_id,
                            "source": estimate.get("estimation_source", "task_graph"),
                            "calls": budget["max_billable_calls"],
                            "input tokens": budget["max_input_tokens"],
                            "output tokens": budget["max_output_tokens"],
                        }
                    )
            if budget_rows:
                st.dataframe(budget_rows, use_container_width=True, hide_index=True)
                aggregate_budget = {
                    key: sum(budget[key] for budget in document_budgets.values())
                    for key in (
                        "max_billable_calls",
                        "max_input_tokens",
                        "max_output_tokens",
                    )
                }
                if (
                    aggregate_budget["max_billable_calls"] > 10_000
                    or aggregate_budget["max_input_tokens"] > 500_000_000
                    or aggregate_budget["max_output_tokens"] > 100_000_000
                ):
                    batch_budget_error = "Aggregate budget exceeds the supported batch limit."
        batch_blockers = literature_start_blockers(
            mode=batch_mode,
            target_stage=batch_target,
            generation_ready=generation_ready,
            real_api_enabled=real_api_enabled,
            confirm_real_api=confirm_batch,
            confirm_ai_final_review=confirm_batch_ai,
        )
        if batch_budget_error:
            batch_blockers.append(batch_budget_error)
        if batch_blockers:
            st.caption(" ".join(batch_blockers))
        if st.button(
            "Freeze and start batch",
            type="primary",
            disabled=(not selected or not backend_available or bool(batch_blockers)),
        ):
            try:
                created_batch = _run_ingestion_operation(
                    running_label="Freezing literature batch…",
                    backend_step="Validating budgets and queuing the batch",
                    completed_label="Literature batch queued",
                    operation=lambda: create_literature_batch(
                        base_url,
                        job_ids=selected,
                        mode=batch_mode,
                        target_stage=batch_target,
                        confirm_real_api=confirm_batch,
                        confirm_ai_final_review=confirm_batch_ai,
                        enforce_cumulative_budget=enforce_batch_cumulative_budget,
                        ai_final_minimum_confidence=batch_ai_confidence,
                        aggregate_budget=aggregate_budget,
                        document_budgets=document_budgets,
                    ),
                )
                start_literature_batch(base_url, created_batch["batch_id"])
                st.success(f"Batch {created_batch['batch_id']} queued.")
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))
        if batch_inventory.get("items"):
            st.dataframe(
                [
                    {
                        "batch_id": item["batch_id"],
                        "status": item["status"],
                        "documents": len(item["items"]),
                        "target": item["request"]["target_stage"],
                        "calls": item.get("aggregate_usage", {}).get("billable_calls", 0),
                        "quality": item.get("quality_summary", {}),
                    }
                    for item in batch_inventory["items"]
                ],
                width="stretch",
                hide_index=True,
            )

    with review:
        st.caption(
            "Native-text sources can use delegated AI final review. The AI verifies source-bound "
            "evidence and excludes ambiguous rows; it is recorded as an LLM actor and never as "
            "human_accepted. Human workbook import remains available as an alternative."
        )
        try:
            review_jobs = get_literature_jobs(base_url) if backend_available else {"items": []}
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            review_jobs = {"items": []}
        reviewable = [
            item
            for item in review_jobs.get("items", [])
            if item.get("artifacts", {}).get("review_workbook")
        ]
        if not reviewable:
            st.info("No Stage 4A workbook is ready for final review.")
        else:
            selected_review_job = st.selectbox(
                "Review job",
                [item["job_id"] for item in reviewable],
                format_func=lambda value: next(
                    f"{item['document_id']} · {item['title']}"
                    for item in reviewable
                    if item["job_id"] == value
                ),
            )
            selected_review_record = next(
                item for item in reviewable if item["job_id"] == selected_review_job
            )
            st.markdown("#### Delegated AI final review")
            if not selected_review_record.get("native_text") or selected_review_record.get(
                "ocr_blocking_page_count"
            ):
                st.warning(
                    "This source is OCR-required/scanned and remains excluded from "
                    "ingestion and AI review."
                )
            else:
                ai_controls = st.columns(4)
                ai_calls = int(
                    ai_controls[0].number_input(
                        "AI review max calls", min_value=1, value=80, step=1
                    )
                )
                ai_input = int(
                    ai_controls[1].number_input(
                        "AI review input tokens",
                        min_value=1,
                        value=2_000_000,
                        step=10_000,
                    )
                )
                ai_output = int(
                    ai_controls[2].number_input(
                        "AI review output tokens",
                        min_value=1,
                        value=500_000,
                        step=10_000,
                    )
                )
                ai_confidence = float(
                    ai_controls[3].number_input(
                        "Minimum confidence",
                        min_value=0.5,
                        max_value=1.0,
                        value=0.8,
                        step=0.05,
                    )
                )
                delegate_ai = st.checkbox(
                    "Delegate final evidence review to AI; unresolved rows stay excluded.",
                    key=f"delegate_ai_final_{selected_review_job}",
                )
                ai_review_blockers = literature_start_blockers(
                    mode="deepseek",
                    target_stage="stage4b_ai",
                    generation_ready=generation_ready,
                    real_api_enabled=real_api_enabled,
                    confirm_real_api=True,
                    confirm_ai_final_review=delegate_ai,
                )
                if ai_review_blockers:
                    st.caption(" ".join(ai_review_blockers))
                if st.button(
                    "Run AI final review",
                    type="primary",
                    disabled=bool(ai_review_blockers),
                ):
                    try:
                        ai_reviewed = _run_ingestion_operation(
                            running_label="Running delegated AI review…",
                            backend_step="Reviewing evidence and validating suggestions",
                            completed_label="Delegated AI review complete",
                            operation=lambda: run_literature_ai_final_review(
                                base_url,
                                job_id=selected_review_job,
                                budget={
                                    "max_billable_calls": ai_calls,
                                    "max_input_tokens": ai_input,
                                    "max_output_tokens": ai_output,
                                },
                                minimum_confidence=ai_confidence,
                            ),
                        )
                        st.session_state["literature_review_import"] = {
                            "job_id": selected_review_job,
                            "workbook_sha256": "ai-final",
                            "result": ai_reviewed,
                        }
                        st.success(
                            "AI final review completed. Ambiguous/invalid rows remain unresolved."
                        )
                        st.json(ai_reviewed)
                    except httpx.HTTPError as exc:
                        st.error(_http_error_message(exc))
            st.divider()
            st.markdown("#### Optional human workbook round-trip")
            filled = st.file_uploader(
                "Completed review workbook",
                type=["xlsx"],
                key=f"filled_review_{selected_review_job}",
            )
            if filled is not None:
                filled_bytes = filled.getvalue()
                filled_digest = hashlib.sha256(filled_bytes).hexdigest()
                if st.button(
                    "Run read-only workbook preflight",
                    key=f"review_preflight_{selected_review_job}_{filled_digest[:12]}",
                ):
                    try:
                        result = _run_ingestion_operation(
                            running_label="Validating the completed workbook…",
                            backend_step=(
                                "Checking its fingerprint, protected fields, decisions, "
                                "evidence, formulas, and dependency closure"
                            ),
                            completed_label="Read-only workbook preflight complete",
                            operation=lambda: preflight_literature_review(
                                base_url,
                                job_id=selected_review_job,
                                filename=filled.name,
                                content=filled_bytes,
                            ),
                        )
                        st.session_state["literature_review_preflight"] = {
                            "job_id": selected_review_job,
                            "workbook_sha256": filled_digest,
                            "result": result,
                        }
                    except httpx.HTTPError as exc:
                        st.error(_http_error_message(exc))
                preflight_state = st.session_state.get("literature_review_preflight")
                preflight = (
                    preflight_state.get("result")
                    if preflight_state
                    and preflight_state.get("job_id") == selected_review_job
                    and preflight_state.get("workbook_sha256") == filled_digest
                    else None
                )
                if preflight is not None:
                    preflight_view = workbook_preflight_view(preflight)
                    st.markdown("##### Workbook preflight result")
                    decision_columns = st.columns(5)
                    for column, item in zip(
                        decision_columns,
                        preflight_view["decision_rows"],
                        strict=True,
                    ):
                        column.metric(item["decision"].replace("_", " ").title(), item["count"])

                    if preflight_view["valid"]:
                        st.success(
                            "Preflight passed. The workbook is unchanged outside the allowed "
                            "human-review columns and is ready for deterministic import."
                        )
                        st.info(
                            "Next step: import the explicit human decisions below. Pending or "
                            "deferred rows will remain unresolved; no provider call is made."
                        )
                    else:
                        st.error(
                            "Preflight failed. No decisions were imported and no reviewed "
                            "package was created."
                        )
                        blocking = preflight_view["blocking_count"]
                        warnings = preflight_view["warning_count"]
                        st.caption(f"{blocking} blocking issue(s) · {warnings} warning(s)")
                        if preflight_view["issue_summary_rows"]:
                            st.dataframe(
                                preflight_view["issue_summary_rows"],
                                width="stretch",
                                hide_index=True,
                            )
                        with st.expander("Show row-level issues"):
                            detail_rows = preflight_view["issue_detail_rows"]
                            if detail_rows:
                                st.dataframe(
                                    detail_rows,
                                    width="stretch",
                                    hide_index=True,
                                    height=min(560, 72 + 35 * min(len(detail_rows), 14)),
                                )
                            else:
                                st.caption("No row-level issue details were returned.")
                        st.info(
                            "Next step: return to a fresh downloaded review workbook, change "
                            "only the documented human-review columns, save it as .xlsx, upload "
                            "the corrected file, and run this preflight again."
                        )

                    with st.expander("Technical preflight report"):
                        st.json(preflight)

                    if preflight_view["valid"] and st.button(
                        "Import reviewed decisions and reconcile",
                        type="primary",
                        key=f"review_import_{selected_review_job}_{filled_digest[:12]}",
                    ):
                        try:
                            imported = _run_ingestion_operation(
                                running_label="Importing reviewed decisions…",
                                backend_step=(
                                    "Applying explicit decisions and reconciling the formal package"
                                ),
                                completed_label="Human review import complete",
                                operation=lambda: import_literature_review(
                                    base_url,
                                    job_id=selected_review_job,
                                    filename=filled.name,
                                    content=filled_bytes,
                                ),
                            )
                            st.session_state["literature_review_import"] = {
                                "job_id": selected_review_job,
                                "workbook_sha256": filled_digest,
                                "result": imported,
                            }
                            st.success(
                                "Human decisions imported into an append-only reviewed revision."
                            )
                        except httpx.HTTPError as exc:
                            st.error(_http_error_message(exc))
            imported_state = st.session_state.get("literature_review_import")
            imported = (
                imported_state.get("result")
                if imported_state
                and imported_state.get("job_id") == selected_review_job
                and (
                    (filled is None and imported_state.get("workbook_sha256") == "ai-final")
                    or (
                        filled is not None
                        and imported_state.get("workbook_sha256") == filled_digest
                    )
                )
                else None
            )
            if imported is not None:
                st.json(imported)
                reviewer = st.text_input("Reviewer identity", key="literature_release_reviewer")
                confirm_release = st.checkbox(
                    "I confirm this reviewed package may be released to SQL and ChromaDB.",
                    key="literature_confirm_release",
                )
                if st.button(
                    "Publish reviewed package",
                    disabled=not reviewer or not confirm_release,
                    type="primary",
                ):
                    try:
                        released = release_literature_job(
                            base_url,
                            job_id=selected_review_job,
                            reviewer=reviewer,
                            confirm_release=confirm_release,
                        )
                        st.success(f"Release {released['release_id']} completed.")
                        st.json(released)
                    except httpx.HTTPError as exc:
                        st.error(_http_error_message(exc))
        if backend_available:
            try:
                releases = get_literature_releases(base_url)
                if releases.get("items"):
                    st.markdown("#### Released reviewed packages")
                    st.dataframe(releases["items"], width="stretch", hide_index=True)
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

    with catalog:
        search_mode = st.radio(
            "Source",
            ["Human-reviewed releases (SQL + ChromaDB)", "Active Stage 3C working artifacts"],
            horizontal=True,
            help=(
                "Formal releases are the production data plane. Stage 3C artifacts include "
                "unresolved, quarantined, and assessment records and are shown only for audit."
            ),
        )
        formal_mode = search_mode.startswith("Human-reviewed")
        try:
            if backend_available and formal_mode:
                release_data = get_literature_releases(base_url)
                documents = [
                    item
                    for item in release_data.get("items", [])
                    if item.get("status") == "released"
                ]
                analytics = get_literature_release_analytics(base_url)
            elif backend_available:
                catalog_data = get_literature_catalog(base_url)
                documents = catalog_data.get("items", [])
                analytics = get_literature_analytics(base_url)
            else:
                documents, analytics = [], {}
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            documents, analytics = [], {}
        if analytics:
            metric_columns = st.columns(5)
            metric_columns[0].metric("Documents", analytics["document_count"])
            metric_keys = (
                ["sample", "formulation_fact", "test_method", "measurement"]
                if formal_mode
                else ["samples", "formulation_facts", "test_methods", "measurements"]
            )
            for index, key in enumerate(metric_keys, start=1):
                metric_columns[index].metric(
                    key.replace("_", " ").title(), analytics["entity_totals"].get(key, 0)
                )
            chart_data = analytics.get("measurement_fields") or analytics.get("formulation_fields")
            if chart_data:
                st.bar_chart(chart_data)
        document_options = ["All", *[item["document_id"] for item in documents]]
        search_columns = st.columns(3)
        selected_document = search_columns[0].selectbox("Document", document_options)
        entity_type = search_columns[1].selectbox(
            "Entity",
            [
                "All",
                "samples",
                "formulation_facts",
                "procedures",
                "test_methods",
                "measurements",
                "derived_features",
                "experiment_series",
            ],
        )
        query = search_columns[2].text_input("Search source-derived fields")
        st.caption(
            (
                "Production view: active human-reviewed or owner-delegated formal "
                "releases indexed in SQL and ChromaDB."
            )
            if formal_mode
            else (
                "Audit view: active Stage 3C working artifacts may contain unresolved, "
                "quarantined, or not-computable records and are not formal releases."
            )
        )
        released_entity_type = {
            "samples": "sample",
            "formulation_facts": "formulation_fact",
            "procedures": "procedure_step",
            "test_methods": "test_method",
            "measurements": "measurement",
            "derived_features": "derived_feature",
            "experiment_series": "experiment_series",
        }.get(entity_type)
        try:
            facts = (
                hybrid_search_literature(
                    base_url,
                    document_id=None if selected_document == "All" else selected_document,
                    entity_type=released_entity_type,
                    query=query,
                    limit=200,
                )
                if formal_mode
                else search_literature_facts(
                    base_url,
                    document_id=None if selected_document == "All" else selected_document,
                    entity_type=None if entity_type == "All" else entity_type,
                    query=query,
                    limit=200,
                )
            )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))
            facts = {"items": [], "total": 0}
        st.caption(
            f"{facts['total']} matching "
            + ("formal entities" if formal_mode else "Stage 3C working records")
        )
        st.dataframe(
            [
                {
                    "document_id": item["document_id"],
                    "entity_type": item["entity_type"],
                    "entity_id": item["entity_id"],
                    "review_authority": item.get("review_authority"),
                    "vector_score": item.get("vector_score"),
                    "evidence_ids": item.get("evidence_ids", []),
                    "data": json.dumps(
                        item.get("data", item.get("payload", {})),
                        ensure_ascii=False,
                    ),
                }
                for item in facts["items"]
            ],
            width="stretch",
            hide_index=True,
        )


st.set_page_config(page_title="AquaPU Copilot", page_icon="🧪", layout="wide")

st.title("AquaPU Copilot")
st.caption(
    "Evidence-grounded literature, experiment analytics, and bounded hypothesis design "
    "for waterborne polyurethane R&D"
)

st.warning(
    "This Demo contains both synthetic records and locally supplied, human-reviewed "
    "or owner-delegated AI-reviewed real literature. Select the data source explicitly. "
    "Outputs remain research "
    "hypotheses—not industrial, safety, or production recommendations."
)

if _is_enabled(os.getenv("SINGLE_PROCESS_MODE")):

    @st.cache_resource(show_spinner="Starting the AquaPU API and loading data…")
    def _local_api_url() -> str:
        return start_local_backend()

    api_base_url = _local_api_url()
else:
    api_base_url = os.getenv("FRONTEND_API_BASE_URL", "http://localhost:8000")
health: dict[str, Any] = {}
try:
    health = get_health(api_base_url)
except httpx.HTTPError as exc:
    st.error(f"Backend unavailable at {api_base_url}: {exc}")
    backend_available = False
else:
    st.success("Backend connected")
    backend_available = True
active_llm = health["llm_provider"] if backend_available else os.getenv("LLM_PROVIDER", "mock")
active_embedding = (
    health["embedding_provider"] if backend_available else os.getenv("EMBEDDING_PROVIDER", "mock")
)
_render_system_status(
    backend_available=backend_available,
    llm_provider=active_llm,
    generation_ready=bool(health.get("generation_ready")) if backend_available else False,
    real_api_enabled=(bool(health.get("real_api_enabled")) if backend_available else False),
    embedding_provider=active_embedding,
    embedding_dimension=(health.get("embedding_dimension") if backend_available else None),
)

(
    overview_tab,
    literature_tab,
    ingestion_tab,
    explorer_tab,
    analytics_tab,
    assistant_tab,
    reports_tab,
    designer_tab,
) = st.tabs(
    [
        "Overview",
        "Literature Extraction",
        "Data Ingestion",
        "Experiment Explorer",
        "Property Analytics",
        "R&D Assistant",
        "Report Center",
        "Next Experiment Designer",
    ]
)

with overview_tab:
    st.subheader("Project status")
    st.write(
        "Milestones 1–8 provide structured experiments, review-first ingestion, "
        "interactive exploration, an offline evidence-grounded R&D assistant, and "
        "reproducible modeling, bounded hypotheses, and traceable reports."
    )
    if backend_available:
        st.json(health)

with ingestion_tab:
    st.subheader("Upload experiments")
    st.write(
        "Upload a UTF-8 CSV or XLSX table. Review column mapping, normalized values, "
        "warnings, and errors before confirming persistence."
    )
    uploaded_file = st.file_uploader(
        "Experiment table",
        type=["csv", "xlsx"],
        disabled=not backend_available,
    )

    if uploaded_file is not None:
        file_content = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_content).hexdigest()
        if st.session_state.get("import_file_hash") != file_hash:
            st.session_state["import_file_hash"] = file_hash
            st.session_state.pop("import_preview", None)
            st.session_state.pop("import_result", None)

        if st.button("Analyze upload", type="primary"):
            try:
                st.session_state["import_preview"] = _run_ingestion_operation(
                    running_label="Analyzing experiment table…",
                    backend_step="Mapping columns and validating rows",
                    completed_label="Experiment table analysis complete",
                    operation=lambda: preview_experiment_import(
                        api_base_url,
                        filename=uploaded_file.name,
                        content=file_content,
                    ),
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

        preview: dict[str, Any] | None = st.session_state.get("import_preview")
        if preview is not None:
            st.markdown("#### Column mapping")
            mapping: dict[str, str] = {}
            options = ["(ignore)", *preview["canonical_fields"]]
            columns = st.columns(2)
            for index, source_column in enumerate(preview["source_columns"]):
                detected = preview["detected_mapping"].get(source_column, "(ignore)")
                selected = columns[index % 2].selectbox(
                    source_column,
                    options,
                    index=options.index(detected),
                    key=f"mapping_{file_hash}_{source_column}",
                )
                mapping[source_column] = "" if selected == "(ignore)" else selected

            if st.button("Apply mapping and revalidate"):
                try:
                    preview = _run_ingestion_operation(
                        running_label="Revalidating column mapping…",
                        backend_step="Applying the mapping and validating normalized rows",
                        completed_label="Column mapping validated",
                        operation=lambda: preview_experiment_import(
                            api_base_url,
                            filename=uploaded_file.name,
                            content=file_content,
                            column_mapping=mapping,
                        ),
                    )
                    st.session_state["import_preview"] = preview
                except httpx.HTTPError as exc:
                    st.error(_http_error_message(exc))

            _render_import_preview(preview)

            if _is_enabled(os.getenv("PUBLIC_DEMO")):
                st.info("Public mode is read-only; experiment persistence is disabled.")
            elif st.button(
                "Confirm and persist reviewed rows",
                type="primary",
                disabled=not preview["ready_to_import"],
            ):
                try:
                    result = _run_ingestion_operation(
                        running_label="Importing reviewed experiments…",
                        backend_step="Persisting validated rows and updating indexes",
                        completed_label="Experiment import complete",
                        operation=lambda: confirm_experiment_import(
                            api_base_url,
                            filename=uploaded_file.name,
                            content=file_content,
                            column_mapping=preview["detected_mapping"],
                        ),
                    )
                    st.session_state["import_result"] = result
                except httpx.HTTPError as exc:
                    st.error(_http_error_message(exc))

            result = st.session_state.get("import_result")
            if result:
                if result["inserted"]:
                    st.success(result["message"])
                else:
                    st.info(result["message"])

    _render_lab_report_extraction(api_base_url, backend_available)
    _render_knowledge_ingestion(api_base_url, backend_available)

with literature_tab:
    _render_literature_workspace(api_base_url, backend_available, health)

with explorer_tab:
    _render_experiment_explorer(api_base_url, backend_available)

with analytics_tab:
    _render_property_analytics(api_base_url, backend_available)

with assistant_tab:
    _render_rd_assistant(api_base_url, backend_available)

with reports_tab:
    _render_report_center(api_base_url, backend_available)

with designer_tab:
    _render_next_experiment_designer(api_base_url, backend_available)
