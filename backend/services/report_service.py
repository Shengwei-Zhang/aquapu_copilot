"""Deterministic, source-labeled Markdown report generation."""

from datetime import UTC, datetime
from pathlib import Path

from backend.domain.modeling import ModelCard
from backend.domain.reports import ReportGenerateRequest, ReportRead
from backend.domain.schemas import ExperimentDetail
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.model_repository import ModelRepository

REPORT_TITLES = {
    "experiment_comparison": "Experiment Comparison Report",
    "formulation_optimization": "Formulation Optimization Report",
    "failure_analysis": "Failure Analysis Report",
    "project_progress": "AquaPU Copilot Project Progress Report",
}

RESPONSIBLE_USE = (
    "This report is generated from synthetic or user-uploaded evidence. It does "
    "not provide validated industrial, safety, regulatory, or production guidance. "
    "All hypotheses require qualified chemist review and laboratory verification."
)


def _value(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _experiment_table(details: list[ExperimentDetail]) -> str:
    rows = []
    for item in details:
        process = item.process_conditions
        results = item.characterization_results
        rows.append(
            f"| {item.experiment_id} | {_value(item.formulation_family)} | "
            f"{_value(item.substrate_a)} / {_value(item.substrate_b)} | "
            f"{_value(process.nco_oh_ratio if process else None)} | "
            f"{_value(results.solid_content_pct if results else None)} | "
            f"{_value(results.viscosity_mpas if results else None)} | "
            f"{_value(results.dry_peel_n_15mm if results else None)} | "
            f"{_value(results.wet_peel_n_15mm if results else None)} |"
        )
    return "\n".join(
        [
            "| Experiment | Family | Substrates | NCO/OH | Solids (%) | "
            "Viscosity (mPa·s) | Dry peel | Wet peel |",
            "|---|---|---|---:|---:|---:|---:|---:|",
            *rows,
        ]
    )


def _model_table(cards: list[ModelCard]) -> str:
    if not cards:
        return "No model cards were selected."
    rows = []
    for card in cards:
        selected = next(
            metric for metric in card.metrics if metric.algorithm == card.selected_algorithm
        )
        rows.append(
            f"| {card.model_id} | {card.target} | {card.selected_algorithm} | "
            f"{selected.cv_mae_mean:.4g} ± {selected.cv_mae_std:.4g} | "
            f"{card.baseline_outperformed} | {card.sample_count} |"
        )
    return "\n".join(
        [
            "| Model ID | Target | Algorithm | CV MAE | Beats baseline | Rows |",
            "|---|---|---|---:|---|---:|",
            *rows,
        ]
    )


def _comparison_report(details: list[ExperimentDetail]) -> list[str]:
    return [
        "## Observed experimental records",
        "",
        _experiment_table(details),
        "",
        "## Interpretation boundary",
        "",
        (
            "Values above are observed structured records. Differences may also reflect "
            "substrate, process, test-method, replicate, or missing-data effects; this "
            "report does not infer causation."
        ),
        "",
        "## Suggested verification",
        "",
        "- Confirm units, test standards, and replicate counts.",
        "- Compare formulation and process changes one variable at a time.",
        "- Repeat measurements on a common substrate pair before drawing conclusions.",
    ]


def _failure_report(details: list[ExperimentDetail]) -> list[str]:
    sections = [
        "## Observed outcomes",
        "",
        _experiment_table(details),
        "",
        "## Recorded failure evidence",
        "",
    ]
    for detail in details:
        results = detail.characterization_results
        sections.extend(
            [
                f"### {detail.experiment_id}",
                "",
                f"- Data quality: `{detail.data_quality_status}`",
                f"- Failure mode: {_value(results.failure_mode if results else None)}",
                f"- Notes: {_value(detail.notes)}",
                "",
            ]
        )
    sections.extend(
        [
            "## System-generated hypotheses",
            "",
            (
                "- Check whether low wet peel co-occurs with hydrophilic composition, "
                "incomplete drying, or substrate-specific failure."
            ),
            "- Verify viscosity and solids before attributing failure to chemistry.",
            "- Treat missing or warning-status values as unresolved evidence.",
            "",
            "## Recommended tests",
            "",
            "- Repeat dry and wet peel with controlled coat weight and conditioning.",
            "- Record cohesive, adhesive, or substrate failure mode.",
            "- Confirm solid content, pH, viscosity, and dispersion stability.",
        ]
    )
    return sections


def _optimization_report(
    details: list[ExperimentDetail],
    cards: list[ModelCard],
    request: ReportGenerateRequest,
) -> list[str]:
    sections = [
        "## Historical evidence",
        "",
        _experiment_table(details) if details else "No experiments were selected.",
        "",
        "## Model evidence",
        "",
        _model_table(cards),
        "",
    ]
    if request.recommendation:
        sections.extend(
            [
                "## Ranked experiment hypotheses",
                "",
                "| Candidate | Substrates | Dry peel | Wet peel | Viscosity | Uncertainty/OOD |",
                "|---|---|---:|---:|---:|---|",
            ]
        )
        for candidate in request.recommendation.selected_candidates:
            sections.append(
                f"| {candidate.candidate_id} | {candidate.substrate_pair} | "
                f"{candidate.predicted_dry_peel.value:.3g} | "
                f"{candidate.predicted_wet_peel.value:.3g} | "
                f"{candidate.predicted_viscosity.value:.4g} | "
                f"dry ±{candidate.predicted_dry_peel.uncertainty:.3g}; "
                f"wet ±{candidate.predicted_wet_peel.uncertainty:.3g}; "
                f"viscosity ±{candidate.predicted_viscosity.uncertainty:.3g}; "
                f"OOD {candidate.out_of_distribution_score:.3f} |"
            )
        sections.extend(
            [
                "",
                "## Candidate risks and validation",
                "",
            ]
        )
        for candidate in request.recommendation.selected_candidates:
            sections.extend(
                [
                    f"### {candidate.candidate_id}",
                    "",
                    *[f"- Risk: {risk}" for risk in candidate.risk_flags],
                    *[f"- Test: {test}" for test in candidate.recommended_validation_tests],
                    "",
                ]
            )
    else:
        sections.extend(
            [
                "## Recommendation status",
                "",
                (
                    "No bounded recommendation result was attached. Generate candidates "
                    "in Next Experiment Designer and include them in a new report."
                ),
            ]
        )
    return sections


def _progress_report(
    experiment_repository: ExperimentRepository,
    document_repository: DocumentRepository,
    model_repository: ModelRepository,
) -> list[str]:
    details = experiment_repository.all_details()
    quality_counts: dict[str, int] = {}
    for detail in details:
        quality_counts[detail.data_quality_status] = (
            quality_counts.get(detail.data_quality_status, 0) + 1
        )
    documents = document_repository.list()
    models = model_repository.list_models()
    return [
        "## Delivery status",
        "",
        "| Capability | Status | Evidence |",
        "|---|---|---|",
        "| Structured experiments and ingestion | Complete | Review-first CSV/XLSX flow |",
        "| Experiment exploration | Complete | Filters, details, similarity, export |",
        "| Evidence-grounded RAG | Complete | Routed answers and source quotes |",
        "| Property modeling | Complete | Baselines, CV, diagnostics, model cards |",
        "| Next-experiment hypotheses | Complete | Constraints, uncertainty, OOD |",
        "| Reports and delivery automation | Complete | Markdown reports, CI, Docker |",
        "",
        "## Current inventories",
        "",
        f"- Structured experiments: **{len(details)}**",
        f"- Data quality counts: **{quality_counts}**",
        f"- Indexed knowledge documents: **{documents.total}**",
        f"- Persisted model cards: **{models.total}**",
        "",
        "## Remaining limitations",
        "",
        "- Demonstration records and documents are synthetic.",
        "- Predictive models are small-sample exploratory baselines.",
        "- There is no industrial validation, ELN/LIMS integration, or safety approval.",
        "- Recommendations remain hypotheses requiring laboratory review.",
    ]


def generate_report(
    request: ReportGenerateRequest,
    experiment_repository: ExperimentRepository,
    document_repository: DocumentRepository,
    model_repository: ModelRepository,
    artifact_dir: Path,
) -> ReportRead:
    """Generate, save, and return an immutable Markdown report."""

    details = []
    for experiment_id in request.experiment_ids:
        detail = experiment_repository.get(experiment_id)
        if detail is None:
            msg = f"Experiment '{experiment_id}' was not found."
            raise ValueError(msg)
        details.append(detail)

    cards = []
    for model_id in request.model_ids:
        card = model_repository.get(model_id)
        if card is None:
            msg = f"Model '{model_id}' was not found."
            raise ValueError(msg)
        cards.append(card)

    created_at = datetime.now(UTC)
    report_id = f"{request.report_type}-{created_at.strftime('%Y%m%dT%H%M%S%fZ')}"
    title = request.title or REPORT_TITLES[request.report_type]
    content = [
        f"# {title}",
        "",
        f"- Report ID: `{report_id}`",
        f"- Generated: {created_at.isoformat()}",
        f"- Report type: `{request.report_type}`",
        "",
        "> " + RESPONSIBLE_USE,
        "",
    ]
    if request.report_type == "experiment_comparison":
        content.extend(_comparison_report(details))
    elif request.report_type == "failure_analysis":
        content.extend(_failure_report(details))
    elif request.report_type == "formulation_optimization":
        content.extend(_optimization_report(details, cards, request))
    else:
        content.extend(
            _progress_report(
                experiment_repository,
                document_repository,
                model_repository,
            )
        )
    source_references = [
        *[f"experiment:{item.experiment_id}" for item in details],
        *[f"model:{item.model_id}" for item in cards],
    ]
    if request.recommendation:
        source_references.extend(
            f"candidate:{item.candidate_id}" for item in request.recommendation.selected_candidates
        )
    content.extend(
        [
            "",
            "## Source references",
            "",
            *(
                [f"- `{reference}`" for reference in source_references]
                or ["- No item-level sources selected; inventory counts came from SQLite."]
            ),
            "",
            "## Responsible-use statement",
            "",
            RESPONSIBLE_USE,
            "",
        ]
    )
    markdown = "\n".join(content)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / f"{report_id}.md"
    artifact_path.write_text(markdown, encoding="utf-8")
    return ReportRead(
        report_id=report_id,
        report_type=request.report_type,
        title=title,
        created_at=created_at,
        markdown_content=markdown,
        artifact_path=str(artifact_path),
        source_references=source_references,
    )
