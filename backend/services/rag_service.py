"""Evidence-grounded assistant orchestration."""

import json
import re

from pydantic import BaseModel, Field

from backend.core.exceptions import AquaPUError
from backend.domain.assistant import (
    AnswerCitation,
    AssistantQueryRequest,
    AssistantQueryResponse,
)
from backend.domain.enums import QueryRoute
from backend.domain.schemas import ExperimentDetail, ExperimentSummary
from backend.llm.base import TextGenerationClient
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.query_router import route_query
from backend.services.vector_store import ChromaVectorStore, RetrievedChunk

MIN_RELEVANCE_SCORE = 0.08


class GroundedSynthesis(BaseModel):
    """Schema enforced on generated answers before they reach the user."""

    conclusion: str
    experiment_evidence: list[str] = Field(default_factory=list)
    literature_evidence: list[str] = Field(default_factory=list)
    conflicting_or_missing_evidence: str
    suggested_verification: list[str] = Field(default_factory=list)
    cited_source_ids: list[str] = Field(default_factory=list)


def answer_query(
    request: AssistantQueryRequest,
    *,
    experiment_repository: ExperimentRepository,
    vector_store: ChromaVectorStore,
    generation_client: TextGenerationClient | None = None,
) -> AssistantQueryResponse:
    """Answer from retrieved documents and structured records only."""

    route = request.route or route_query(request.question)
    if route == QueryRoute.OUT_OF_SCOPE:
        return _response(
            route=route,
            conclusion="This question is outside the AquaPU R&D support scope.",
            missing="No waterborne polyurethane experiment or knowledge evidence was requested.",
            insufficient=True,
        )

    experiment_evidence: list[str] = []
    citations: list[AnswerCitation] = []
    if route in {QueryRoute.STRUCTURED_DATA, QueryRoute.MIXED_ANALYSIS}:
        evidence, structured_citations = _structured_evidence(
            request.question,
            experiment_repository,
            request.corpus_source,
        )
        experiment_evidence.extend(evidence)
        citations.extend(structured_citations)

    literature_evidence: list[str] = []
    retrieved: list[RetrievedChunk] = []
    if route in {QueryRoute.LITERATURE_RAG, QueryRoute.MIXED_ANALYSIS}:
        collections = {
            "synthetic": ("literature_chunks",),
            "real": ("literature_chunks_real",),
            "all": ("literature_chunks", "literature_chunks_real"),
        }[request.corpus_source]
        retrieved = [
            item
            for item in vector_store.query(
                request.question,
                top_k=request.top_k,
                collections=collections,
            )
            if item.relevance_score >= MIN_RELEVANCE_SCORE
        ]
        for item in retrieved[:6]:
            source_id = str(item.metadata.get("document_id", "unknown"))
            title = str(item.metadata.get("title", item.metadata.get("filename", "Source")))
            citation_label = f"[{source_id}#{item.chunk_id.split(':')[-1]}]"
            quote = _quote(item.text)
            literature_evidence.append(f"{title}: {quote} {citation_label}")
            citations.append(
                AnswerCitation(
                    source_id=source_id,
                    title=title,
                    source_type=str(item.metadata.get("document_type", "document")),
                    page_number=_optional_int(item.metadata.get("page_number")),
                    chunk_id=item.chunk_id,
                    quote=quote,
                    relevance_score=round(item.relevance_score, 6),
                )
            )

    has_evidence = bool(experiment_evidence or literature_evidence)
    if not has_evidence:
        return _response(
            route=route,
            conclusion="The indexed evidence is insufficient to answer this question.",
            missing=(
                "No sufficiently relevant experiment record or document chunk was found. "
                "No measurement or mechanism claim has been inferred."
            ),
            insufficient=True,
        )

    if literature_evidence:
        conclusion = (
            "The indexed sources provide potentially relevant evidence, but the claims "
            "remain hypotheses until checked against the target formulation and test method."
        )
    else:
        conclusion = "The structured dataset provides the following observed result."

    missing = (
        "Evidence comes from synthetic or user-uploaded sources and may use different "
        "formulations, substrates, and test methods."
    )
    if len({citation.source_id for citation in citations}) < 2:
        missing += " Independent corroboration is limited."
    extractive_response = _response(
        route=route,
        conclusion=conclusion,
        experiment_evidence=experiment_evidence,
        literature_evidence=literature_evidence,
        missing=missing,
        verification=[
            "Confirm the cited source context and test method.",
            "Run controlled replicates on the target substrate pair.",
            "Record contradictory outcomes rather than reconciling them automatically.",
        ],
        citations=citations,
        insufficient=False,
    )
    if generation_client is None:
        return extractive_response
    try:
        return _generate_grounded_response(
            request,
            route,
            experiment_evidence,
            literature_evidence,
            citations,
            generation_client,
        )
    except (AquaPUError, ValueError, TypeError) as exc:
        metrics = getattr(generation_client, "last_call_metrics", None)
        return extractive_response.model_copy(
            update={
                "generation_status": "deepseek_called_fallback",
                "generation_model": metrics.model if metrics else None,
                "provider_request_id": (
                    metrics.provider_request_id if metrics else None
                ),
                "generation_error": type(exc).__name__,
            }
        )


def _generate_grounded_response(
    request: AssistantQueryRequest,
    route: QueryRoute,
    experiment_evidence: list[str],
    literature_evidence: list[str],
    citations: list[AnswerCitation],
    generation_client: TextGenerationClient,
) -> AssistantQueryResponse:
    allowed_ids = {item.source_id for item in citations}
    evidence = {
        "question": request.question,
        "experiment_evidence": experiment_evidence,
        "literature_evidence": literature_evidence,
        "allowed_source_ids": sorted(allowed_ids),
    }
    synthesis = generation_client.generate_structured(
        (
            "You are a materials R&D assistant. Use only the supplied evidence. "
            "Never invent values, mechanisms, experiments, or citations. Clearly distinguish "
            "observations from hypotheses and recommend controlled verification. "
            "cited_source_ids must contain one or more exact IDs from allowed_source_ids; "
            "do not include chunk suffixes."
        ),
        json.dumps(evidence, ensure_ascii=False),
        GroundedSynthesis,
    )
    cited_ids = {
        source_id.split("#", 1)[0]
        for source_id in synthesis.cited_source_ids
    }
    if not cited_ids or not cited_ids.issubset(allowed_ids):
        raise ValueError("Generated citations are empty or outside the retrieval whitelist.")
    selected_sources = [item for item in citations if item.source_id in cited_ids]
    rendered = _render_markdown(
        synthesis.conclusion,
        synthesis.experiment_evidence,
        synthesis.literature_evidence,
        synthesis.conflicting_or_missing_evidence,
        synthesis.suggested_verification,
        selected_sources,
    )
    metrics = getattr(generation_client, "last_call_metrics", None)
    return AssistantQueryResponse(
        route=route,
        conclusion=synthesis.conclusion,
        experiment_evidence=synthesis.experiment_evidence,
        literature_evidence=synthesis.literature_evidence,
        conflicting_or_missing_evidence=synthesis.conflicting_or_missing_evidence,
        suggested_verification=synthesis.suggested_verification,
        sources=selected_sources,
        insufficient_evidence=False,
        rendered_markdown=rendered,
        generation_status="deepseek_generated",
        generation_model=metrics.model if metrics else None,
        provider_request_id=(
            metrics.provider_request_id if metrics else None
        ),
    )


def _structured_evidence(
    question: str,
    repository: ExperimentRepository,
    corpus_source: str,
) -> tuple[list[str], list[AnswerCitation]]:
    source_type = {
        "synthetic": "synthetic",
        "real": "gpt56_reviewed_literature",
        "all": None,
    }[corpus_source]
    experiment_match = re.search(
        r"\b(?:EXP-\d+|[A-Z]+-EXP-\d+)\b",
        question,
        flags=re.IGNORECASE,
    )
    if experiment_match:
        experiment_id = experiment_match.group(0).upper()
        detail = repository.get(experiment_id)
        if detail and (source_type is None or detail.source_type == source_type):
            return _detail_evidence(detail)

    normalized = question.lower()
    target = None
    if ("highest" in normalized or "最高" in normalized) and (
        "wet peel" in normalized or "湿剥离" in normalized
    ):
        target = "wet_peel_n_15mm"
    elif ("highest" in normalized or "最高" in normalized) and (
        "dry peel" in normalized or "干剥离" in normalized
    ):
        target = "dry_peel_n_15mm"
    if target:
        _, experiments = repository.search(
            offset=0,
            limit=500,
            source_type=source_type,
        )
        candidates = [
            experiment for experiment in experiments if getattr(experiment, target) is not None
        ]
        if candidates:
            best = max(candidates, key=lambda item: getattr(item, target) or float("-inf"))
            return _summary_evidence(best, target)
    return [], []


def _detail_evidence(
    detail: ExperimentDetail,
) -> tuple[list[str], list[AnswerCitation]]:
    results = detail.characterization_results
    statement = (
        f"{detail.experiment_id} used family {detail.formulation_family or 'unspecified'} "
        f"on {detail.substrate_a or 'unspecified'}/{detail.substrate_b or 'unspecified'}; "
        f"dry peel={results.dry_peel_n_15mm if results else None} N/15mm, "
        f"wet peel={results.wet_peel_n_15mm if results else None} N/15mm."
    )
    citation = AnswerCitation(
        source_id=detail.experiment_id,
        title=detail.experiment_id,
        source_type="experiment",
        quote=statement,
        relevance_score=1.0,
    )
    return [f"{statement} [{detail.experiment_id}]"], [citation]


def _summary_evidence(
    summary: ExperimentSummary,
    target: str,
) -> tuple[list[str], list[AnswerCitation]]:
    value = getattr(summary, target)
    statement = (
        f"{summary.experiment_id} has the highest available {target} value: "
        f"{value} in the normalized dataset."
    )
    citation = AnswerCitation(
        source_id=summary.experiment_id,
        title=summary.experiment_id,
        source_type="experiment",
        quote=statement,
        relevance_score=1.0,
    )
    return [f"{statement} [{summary.experiment_id}]"], [citation]


def _response(
    *,
    route: QueryRoute,
    conclusion: str,
    experiment_evidence: list[str] | None = None,
    literature_evidence: list[str] | None = None,
    missing: str,
    verification: list[str] | None = None,
    citations: list[AnswerCitation] | None = None,
    insufficient: bool,
) -> AssistantQueryResponse:
    experiments = experiment_evidence or []
    literature = literature_evidence or []
    suggested = verification or ["Add relevant, reviewable evidence and ask again."]
    sources = citations or []
    rendered = _render_markdown(
        conclusion,
        experiments,
        literature,
        missing,
        suggested,
        sources,
    )
    return AssistantQueryResponse(
        route=route,
        conclusion=conclusion,
        experiment_evidence=experiments,
        literature_evidence=literature,
        conflicting_or_missing_evidence=missing,
        suggested_verification=suggested,
        sources=sources,
        insufficient_evidence=insufficient,
        rendered_markdown=rendered,
    )


def _render_markdown(
    conclusion: str,
    experiments: list[str],
    literature: list[str],
    missing: str,
    verification: list[str],
    sources: list[AnswerCitation],
) -> str:
    experiment_text = "\n".join(f"- {item}" for item in experiments) or "- None."
    literature_text = "\n".join(f"- {item}" for item in literature) or "- None."
    verification_text = "\n".join(f"- {item}" for item in verification)
    source_text = (
        "\n".join(
            f"- {item.source_id}: {item.title}"
            + (f", page {item.page_number}" if item.page_number else "")
            for item in sources
        )
        or "- None."
    )
    return (
        f"## Conclusion\n{conclusion}\n\n"
        f"## Evidence from experiments\n{experiment_text}\n\n"
        f"## Evidence from literature\n{literature_text}\n\n"
        f"## Conflicting or missing evidence\n{missing}\n\n"
        f"## Suggested verification\n{verification_text}\n\n"
        f"## Sources\n{source_text}"
    )


def _quote(text: str, limit: int = 360) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= limit else f"{normalized[: limit - 1]}…"


def _optional_int(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) else None
