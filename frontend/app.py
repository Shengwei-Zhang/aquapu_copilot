"""Streamlit application entrypoint."""

import csv
import hashlib
import io
import json
import os
from contextlib import suppress
from pathlib import Path
from typing import Any

import httpx
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import (
    confirm_experiment_import,
    confirm_lab_report,
    generate_recommendations,
    generate_report,
    get_documents,
    get_experiment,
    get_experiment_filter_options,
    get_health,
    get_model_metrics,
    get_models,
    get_property_analytics,
    get_report,
    get_reports,
    get_similar_experiments,
    ingest_knowledge_document,
    preview_experiment_import,
    preview_knowledge_document,
    preview_lab_report,
    query_assistant,
    search_experiments,
    train_property_model,
)
from frontend.runtime import apply_secrets_to_environment, start_local_backend


def _is_enabled(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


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
        return f"Backend rejected the upload: {exc.response.text}"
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
    try:
        options = get_experiment_filter_options(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        return

    with st.form("experiment_filters"):
        filter_columns = st.columns(4)
        source_label = filter_columns[0].selectbox(
            "Data source",
            ["All", "Synthetic demo", "GPT-5.6 literature"],
        )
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

    if submitted or "experiment_search_result" not in st.session_state:
        parameters: dict[str, str | int | float | None] = {
            "limit": 500,
            "source_type": {
                "Synthetic demo": "synthetic",
                "GPT-5.6 literature": "gpt56_reviewed_literature",
            }.get(source_label),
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
            with st.spinner("Parsing the report and validating source evidence…"):
                st.session_state["lab_report_preview"] = preview_lab_report(
                    base_url,
                    filename=report_file.name,
                    content=content,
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
            result = confirm_lab_report(
                base_url,
                filename=report_file.name,
                fields=reviewed_records,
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
                st.session_state["knowledge_preview"] = preview_knowledge_document(
                    base_url,
                    filename=knowledge_file.name,
                    content=content,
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
                    st.session_state["knowledge_ingest_result"] = ingest_knowledge_document(
                        base_url,
                        filename=knowledge_file.name,
                        content=content,
                        metadata=metadata,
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
        value="What strategies may improve water resistance in waterborne polyurethane?",
        height=100,
    )
    route_label = st.selectbox(
        "Analysis mode",
        [
            "Auto",
            "Structured experiment query",
            "Literature question",
            "Mixed analysis",
        ],
    )
    route_mapping = {
        "Structured experiment query": "structured_data",
        "Literature question": "literature_rag",
        "Mixed analysis": "mixed_analysis",
    }
    source_label = st.selectbox(
        "Knowledge source",
        ["Both", "Real literature (GPT-5.6 reviewed)", "Synthetic demo"],
    )
    source_mapping = {
        "Both": "all",
        "Real literature (GPT-5.6 reviewed)": "real",
        "Synthetic demo": "synthetic",
    }
    if st.button("Ask R&D Assistant", type="primary"):
        try:
            st.session_state["assistant_answer"] = query_assistant(
                base_url,
                question=question,
                route=route_mapping.get(route_label),
                corpus_source=source_mapping[source_label],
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
        st.caption(
            f"Route: {answer['route']} · Generation: {generation_status} · Model: {model}"
        )
        st.markdown(answer["rendered_markdown"])
        if answer["sources"]:
            with st.expander("Source quotes"):
                for source in answer["sources"]:
                    page = f", page {source['page_number']}" if source["page_number"] else ""
                    st.markdown(
                        f"**{source['source_id']} · {source['title']}{page} · "
                        f"score {source['relevance_score']:.3f}**"
                    )
                    st.write(source["quote"])


def _render_model_card(card: dict[str, Any]) -> None:
    st.markdown(f"#### Model card · {card['model_id']}")
    if card["baseline_outperformed"]:
        st.success(card["reliability_warning"])
    else:
        st.warning(card["reliability_warning"])

    summary_columns = st.columns(4)
    summary_columns[0].metric("Selected algorithm", card["selected_algorithm"])
    summary_columns[1].metric("Training rows", card["sample_count"])
    summary_columns[2].metric("Scope", card["model_scope"])
    summary_columns[3].metric("Data version", card["data_version"])

    st.markdown("##### Held-out and cross-validation metrics")
    st.dataframe(card["metrics"], width="stretch", hide_index=True)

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
        st.write(card["synthetic_data_warning"])
        st.write(f"Missing-value handling: {card['missing_value_strategy']}")
        st.write(f"Artifact: `{card['artifact_path']}`")
        st.write(f"Features: {', '.join(card['feature_names'])}")


def _render_property_analytics(base_url: str, backend_available: bool) -> None:
    st.subheader("Property Analytics")
    st.write(
        "Inspect target coverage and associations, then compare a median baseline, "
        "ElasticNet, random forest, and extremely randomized trees."
    )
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
    st.caption(analytics["synthetic_data_warning"])

    public_demo = _is_enabled(os.getenv("PUBLIC_DEMO"))
    if public_demo:
        st.info("Public mode uses reproducible pre-trained baseline models.")
    if st.button("Train and compare models", type="primary", disabled=public_demo):
        try:
            with st.spinner("Running held-out evaluation and five-fold cross-validation…"):
                st.session_state["property_model_card"] = train_property_model(
                    base_url,
                    target=target,
                    model_scope=model_scope,
                )
        except httpx.HTTPError as exc:
            st.error(_http_error_message(exc))

    try:
        model_inventory = get_models(base_url)
    except httpx.HTTPError as exc:
        st.error(_http_error_message(exc))
        model_inventory = {"items": []}
    if model_inventory["items"]:
        options = {
            (
                f"{item['target']} · {item['model_scope']} · "
                f"{item['selected_algorithm']} · {item['created_at']}"
            ): item["model_id"]
            for item in model_inventory["items"]
        }
        selected_label = st.selectbox(
            "Open a persisted model card",
            ["Current training result", *options],
        )
        if selected_label != "Current training result":
            try:
                st.session_state["property_model_card"] = get_model_metrics(
                    base_url,
                    options[selected_label],
                )
            except httpx.HTTPError as exc:
                st.error(_http_error_message(exc))

    card = st.session_state.get("property_model_card")
    if card:
        _render_model_card(card)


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
                {"variable": key, "value": value}
                for key, value in candidate["formulation_variables"].items()
            ],
            width="stretch",
            hide_index=True,
        )
    with details[1]:
        st.markdown("##### Process variables")
        st.dataframe(
            [
                {"variable": key, "value": value}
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


def _render_next_experiment_designer(
    base_url: str,
    backend_available: bool,
) -> None:
    st.subheader("Next Experiment Designer")
    st.write(
        "Generate three diverse candidates inside approved raw-material and process "
        "bounds. Results are ranked hypotheses, not formulation instructions."
    )
    if not backend_available:
        st.info("Start the backend to generate candidates.")
        return
    try:
        options = get_experiment_filter_options(base_url)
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
            f"Generated {result['generated_candidates']} · "
            f"valid {result['valid_candidates']} · {result['search_method']}"
        )
        for candidate in result["selected_candidates"]:
            _render_recommendation_candidate(candidate)
            st.divider()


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


st.set_page_config(page_title="AquaPU Copilot", page_icon="🧪", layout="wide")

st.title("AquaPU Copilot")
st.caption(
    "Evidence-grounded literature, experiment analytics, and bounded hypothesis design "
    "for waterborne polyurethane R&D"
)

st.warning(
    "This Demo contains both synthetic records and locally supplied, GPT-5.6-reviewed "
    "real literature. Select the data source explicitly. Outputs remain research "
    "hypotheses—not industrial, safety, or production recommendations."
)
with st.sidebar:
    st.subheader("System")
    llm_status = st.empty()
    embedding_status = st.empty()
    st.write(
        "Mode: `public read-only`"
        if _is_enabled(os.getenv("PUBLIC_DEMO"))
        else "Mode: `private writable`"
    )
    st.caption("Every generated claim must remain linked to retrieved source evidence.")

if _is_enabled(os.getenv("SINGLE_PROCESS_MODE")):

    @st.cache_resource(show_spinner="Starting the AquaPU API and loading data…")
    def _local_api_url() -> str:
        return start_local_backend()

    api_base_url = _local_api_url()
else:
    api_base_url = os.getenv("FRONTEND_API_BASE_URL", "http://localhost:8000")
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
    health["embedding_provider"]
    if backend_available
    else os.getenv("EMBEDDING_PROVIDER", "mock")
)
llm_status.write(f"LLM: `{active_llm}`")
embedding_status.write(f"Embeddings: `{active_embedding}`")

(
    overview_tab,
    ingestion_tab,
    explorer_tab,
    analytics_tab,
    designer_tab,
    reports_tab,
    assistant_tab,
) = st.tabs(
    [
        "Overview",
        "Data Ingestion",
        "Experiment Explorer",
        "Property Analytics",
        "Next Experiment Designer",
        "Report Center",
        "R&D Assistant",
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
                st.session_state["import_preview"] = preview_experiment_import(
                    api_base_url,
                    filename=uploaded_file.name,
                    content=file_content,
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
                    st.session_state["import_preview"] = preview_experiment_import(
                        api_base_url,
                        filename=uploaded_file.name,
                        content=file_content,
                        column_mapping=mapping,
                    )
                    st.rerun()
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
                    result = confirm_experiment_import(
                        api_base_url,
                        filename=uploaded_file.name,
                        content=file_content,
                        column_mapping=preview["detected_mapping"],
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

with explorer_tab:
    _render_experiment_explorer(api_base_url, backend_available)

with analytics_tab:
    _render_property_analytics(api_base_url, backend_available)

with designer_tab:
    _render_next_experiment_designer(api_base_url, backend_available)

with reports_tab:
    _render_report_center(api_base_url, backend_available)

with assistant_tab:
    _render_rd_assistant(api_base_url, backend_available)
