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
from backend.domain.formal_literature import FormalLiteratureEntity
from backend.domain.models import LiteratureEntityRecord
from backend.domain.schemas import ExperimentDetail, ExperimentSummary
from backend.llm.base import TextGenerationClient
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.formal_literature_explorer import FormalLiteratureExplorerService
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
    formal_release_repository: LiteratureReleaseRepository | None = None,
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
        if request.corpus_source in {"synthetic", "all"}:
            evidence, structured_citations = _synthetic_structured_evidence(
                request.question,
                experiment_repository,
            )
            experiment_evidence.extend(evidence)
            citations.extend(structured_citations)
        if (
            request.corpus_source in {"real", "all"}
            and formal_release_repository is not None
        ):
            evidence, structured_citations = _formal_structured_evidence(
                request.question,
                formal_release_repository,
            )
            experiment_evidence.extend(evidence)
            citations.extend(structured_citations)

    literature_evidence: list[str] = []
    retrieved: list[RetrievedChunk] = []
    exact_formal_sample_match = _has_exact_formal_sample_match(
        experiment_evidence,
        citations,
    )
    if route in {QueryRoute.LITERATURE_RAG, QueryRoute.MIXED_ANALYSIS} and not (
        route == QueryRoute.MIXED_ANALYSIS and exact_formal_sample_match
    ):
        collections = {
            "synthetic": ("literature_chunks",),
            "real": ("literature_chunks_real", "literature_formal_entities"),
            "all": (
                "literature_chunks",
                "literature_chunks_real",
                "literature_formal_entities",
            ),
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
            title = str(
                item.metadata.get(
                    "title",
                    item.metadata.get(
                        "filename",
                        item.metadata.get("entity_type", "Formal literature entity"),
                    ),
                )
            )
            citation_label = f"[{source_id}#{item.chunk_id.split(':')[-1]}]"
            quote = _quote(str(item.metadata.get("source_quote") or item.text))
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

    if request.corpus_source == "real":
        if exact_formal_sample_match:
            missing = (
                "The answer is restricted to the exact reviewed Sample and its linked "
                "formal entities. Unlinked document passages and other documents were "
                "not added as supporting evidence."
            )
        else:
            missing = (
                "Evidence comes from reviewed formal releases and may still use different "
                "formulations, substrates, and test methods."
            )
    elif request.corpus_source == "synthetic":
        missing = (
            "Evidence comes from synthetic demonstration sources and may use different "
            "formulations, substrates, and test methods."
        )
    else:
        missing = (
            "Evidence may combine reviewed formal releases and synthetic demonstration "
            "sources with different formulations, substrates, and test methods."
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
    allowed_citation_labels = sorted(
        {_answer_citation_label(item) for item in citations}
    )
    evidence = {
        "question": request.question,
        "experiment_evidence": experiment_evidence,
        "literature_evidence": literature_evidence,
        "allowed_source_ids": sorted(allowed_ids),
        "allowed_citation_labels": allowed_citation_labels,
    }
    synthesis = generation_client.generate_structured(
        (
            "You are a materials R&D assistant. Use only the supplied evidence. "
            "Never invent values, mechanisms, experiments, or citations. Clearly distinguish "
            "observations from hypotheses and recommend controlled verification. "
            "Every factual sentence in conclusion must end with one or more exact labels "
            "from allowed_citation_labels in square brackets. Prefer the most specific "
            "DOCUMENT#ENTITY or DOCUMENT#CHUNK label; do not shorten it to a document-only "
            "label when a specific label is available. "
            "When the evidence contains formal-release entities for one named Sample, "
            "produce a concise audit-ready dossier. In conclusion, use only the headings "
            "Sample identity, Formulation, Ordered procedure, Test methods, and Performance "
            "results, each on its own line. Use one compact bullet per item and a numbered "
            "list for Ordered procedure. "
            "Do not add a preamble and do not repeat the Sample name in every bullet. "
            "Combine equivalent or repeated entities into one readable bullet and append "
            "every supporting entity citation to that bullet; preserve every distinct "
            "reported value and unit. Present numbered procedure steps in numeric order. "
            "Put missing conditions only in conflicting_or_missing_evidence as concise "
            "newline-separated bullets, not in conclusion, and never fill a missing condition. "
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
    conclusion = _ensure_visible_citations(synthesis.conclusion, cited_ids)
    # Evidence shown to the user must be the verbatim, validator-approved retrieval
    # result.  The generator may explain that evidence, but it must not erase,
    # rewrite, or invent entries in either evidence channel.
    rendered = _render_markdown(
        conclusion,
        experiment_evidence,
        literature_evidence,
        synthesis.conflicting_or_missing_evidence,
        synthesis.suggested_verification,
        selected_sources,
    )
    metrics = getattr(generation_client, "last_call_metrics", None)
    return AssistantQueryResponse(
        route=route,
        conclusion=conclusion,
        experiment_evidence=experiment_evidence,
        literature_evidence=literature_evidence,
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


def _synthetic_structured_evidence(
    question: str,
    repository: ExperimentRepository,
) -> tuple[list[str], list[AnswerCitation]]:
    source_type = "synthetic"
    experiment_match = re.search(
        r"\b(?:EXP-\d+|[A-Z]+-EXP-\d+)\b",
        question,
        flags=re.IGNORECASE,
    )
    if experiment_match:
        experiment_id = experiment_match.group(0).upper()
        detail = repository.get(experiment_id)
        if detail and detail.source_type == source_type:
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


def _formal_structured_evidence(
    question: str,
    repository: LiteratureReleaseRepository,
) -> tuple[list[str], list[AnswerCitation]]:
    sample_evidence = _formal_sample_evidence(question, repository)
    if sample_evidence[0]:
        return sample_evidence
    return _formal_measurement_ranking_evidence(question, repository)


def _has_exact_formal_sample_match(
    evidence_lines: list[str],
    citations: list[AnswerCitation],
) -> bool:
    """Return true when structured retrieval resolved one explicit formal Sample.

    A mixed query with an exact Sample match must not silently broaden into global
    semantic retrieval.  Broad retrieval remains available through the dedicated
    literature route when the user intentionally wants related documents.
    """

    return any(line.startswith("**Sample**") for line in evidence_lines) and any(
        citation.source_type == "formal_release_entity" for citation in citations
    )


def _formal_sample_evidence(
    question: str,
    repository: LiteratureReleaseRepository,
) -> tuple[list[str], list[AnswerCitation]]:
    explorer = FormalLiteratureExplorerService(repository)
    samples = explorer.list_samples(offset=0, limit=500).items
    normalized = question.casefold()
    sample_id_match = re.search(r"\bSMP-[A-Z0-9]+\b", question, re.IGNORECASE)
    matched = None
    if sample_id_match:
        requested_id = sample_id_match.group(0).upper()
        matched = next((item for item in samples if item.sample_id == requested_id), None)
    if matched is None:
        candidates = sorted(samples, key=lambda item: len(item.sample_code), reverse=True)
        matched = next(
            (
                item
                for item in candidates
                if len(item.sample_code.strip()) >= 4
                and item.sample_code.casefold() in normalized
            ),
            None,
        )
    if matched is None:
        return [], []

    detail = explorer.sample_detail(
        document_id=matched.document_id,
        sample_id=matched.sample_id,
    )
    if detail is None:
        return [], []
    evidence_lookup = {
        item.evidence_id: item
        for item in repository.evidence_for_release(matched.release_id)
    }
    entities = [
        detail.sample,
        *sorted(detail.formulation_facts, key=_formal_entity_sort_key),
        *sorted(detail.procedure_steps, key=_formal_entity_sort_key),
        *sorted(detail.test_methods, key=_formal_entity_sort_key),
        *sorted(detail.measurements, key=_formal_entity_sort_key),
    ]
    evidence_lines: list[str] = []
    citations: list[AnswerCitation] = []
    for entity in entities:
        evidence = next(
            (
                evidence_lookup[evidence_id]
                for evidence_id in entity.evidence_ids
                if evidence_id in evidence_lookup
            ),
            None,
        )
        if evidence is None:
            continue
        label = _formal_entity_display_label(entity)
        statement = _formal_entity_statement(matched.sample_code, entity)
        evidence_lines.append(
            f"**{label}** · {statement} "
            f"[{matched.document_id}#{entity.entity_id}]"
        )
        citations.append(
            AnswerCitation(
                source_id=matched.document_id,
                title=f"{matched.sample_code} · {entity.entity_type}",
                source_type="formal_release_entity",
                page_number=evidence.page_number,
                chunk_id=entity.entity_id,
                quote=_quote(evidence.source_quote),
                relevance_score=1.0,
            )
        )
    return evidence_lines, citations


def _formal_measurement_ranking_evidence(
    question: str,
    repository: LiteratureReleaseRepository,
) -> tuple[list[str], list[AnswerCitation]]:
    normalized = question.casefold()
    if not any(term in normalized for term in ("highest", "最高")):
        return [], []
    property_fragment = None
    if "wet peel" in normalized or "湿剥离" in normalized:
        property_fragment = "wet_peel"
    elif "dry peel" in normalized or "干剥离" in normalized:
        property_fragment = "dry_peel"
    if property_fragment is None:
        return [], []

    candidates: list[tuple[float, LiteratureEntityRecord, dict[str, object]]] = []
    for row in repository.search_entities(
        query=None,
        document_id=None,
        entity_type="measurement",
        limit=10_000,
    ):
        payload = _json_dict(row.payload_json)
        field_code = str(
            row.canonical_field_code or payload.get("canonical_property_code") or ""
        )
        if property_fragment not in field_code:
            continue
        numeric_value = _numeric_value(
            payload.get("normalized_value", payload.get("raw_value"))
        )
        if numeric_value is not None:
            candidates.append((numeric_value, row, payload))
    if not candidates:
        return [], []

    value, row, payload = max(candidates, key=lambda item: item[0])
    evidence_lookup = {
        item.evidence_id: item
        for item in repository.evidence_for_release(row.release_id)
    }
    evidence_ids = _json_string_list(row.evidence_ids_json)
    evidence = next(
        (
            evidence_lookup[evidence_id]
            for evidence_id in evidence_ids
            if evidence_id in evidence_lookup
        ),
        None,
    )
    if evidence is None:
        return [], []
    unit = payload.get("normalized_unit") or payload.get("raw_unit") or "unit not stated"
    sample_id = row.sample_id or payload.get("sample_id") or "sample not stated"
    statement = (
        f"Formal Measurement {row.entity_id} reports the highest available "
        f"{property_fragment} value, {value} {unit}, for {sample_id}."
    )
    citation = AnswerCitation(
        source_id=row.document_id,
        title=f"Formal Measurement {row.entity_id}",
        source_type="formal_release_entity",
        page_number=evidence.page_number,
        chunk_id=row.entity_id,
        quote=_quote(evidence.source_quote),
        relevance_score=1.0,
    )
    return [f"{statement} [{row.document_id}#{row.entity_id}]"], [citation]


def _formal_entity_statement(
    sample_code: str,
    entity: FormalLiteratureEntity,
) -> str:
    payload = entity.payload
    entity_type = entity.entity_type
    if entity_type == "sample":
        return f"{sample_code} is a formal Sample in the active reviewed release."
    if entity_type == "formulation_fact":
        material = payload.get("material_name_raw") or payload.get("material_name_canonical")
        value = payload.get("raw_value")
        unit = payload.get("raw_unit")
        return (
            f"{sample_code} formulation records {material or 'an unnamed material'}"
            f"{_value_suffix(value, unit)}."
        )
    if entity_type == "procedure_step":
        sequence = payload.get("sequence") or payload.get("step_order")
        action = payload.get("action") or payload.get("operation") or "unspecified action"
        return f"{sample_code} procedure step {sequence or '?'}: {action}."
    if entity_type == "test_method":
        property_name = (
            payload.get("property_name")
            or payload.get("canonical_property_code")
            or "unspecified property"
        )
        details = _test_method_details(payload)
        suffix = f"; documented conditions: {', '.join(details)}" if details else ""
        return (
            f"{sample_code} has a linked formal TestMethod for {property_name}{suffix}."
        )
    property_name = (
        payload.get("property_name")
        or payload.get("canonical_property_code")
        or "unspecified property"
    )
    return (
        f"{sample_code} Measurement reports {property_name}"
        f"{_value_suffix(payload.get('raw_value'), payload.get('raw_unit'))}"
        f" using {entity.test_method_id or 'an unspecified TestMethod'}."
    )


def _test_method_details(payload: dict[str, object]) -> list[str]:
    """Return only explicitly documented method conditions in stable order."""

    details: list[str] = []
    substrate_pair = payload.get("substrate_pair")
    if isinstance(substrate_pair, list):
        substrates = [str(item) for item in substrate_pair if item]
        if substrates:
            details.append(f"substrates {' / '.join(substrates)}")
    scalar_fields = (
        ("conditioning_state", "conditioning"),
        ("conditioning_medium", "medium"),
        ("conditioning_duration", "conditioning duration"),
        ("peel_angle", "angle"),
        ("test_rate", "rate"),
        ("test_temperature", "temperature"),
        ("standard", "standard"),
        ("instrument", "instrument"),
    )
    for field, label in scalar_fields:
        value = payload.get(field)
        if value is not None and value != "":
            unit = "°" if field == "peel_angle" else ""
            details.append(f"{label} {value}{unit}")
    conditions = payload.get("conditions")
    if isinstance(conditions, dict):
        existing = " ".join(details).casefold()
        for key, value in sorted(conditions.items()):
            if value is None or value == "" or str(value).casefold() in existing:
                continue
            details.append(f"{str(key).replace('_', ' ')} {value}")
    return details


def _formal_entity_display_label(entity: FormalLiteratureEntity) -> str:
    """Return a stable user-facing group label for one reviewed entity."""

    if entity.entity_type == "sample":
        return "Sample"
    if entity.entity_type == "formulation_fact":
        return "Formulation"
    if entity.entity_type == "procedure_step":
        sequence = _sequence_number(entity.payload)
        return f"Procedure step {sequence:g}" if sequence is not None else "Procedure step"
    if entity.entity_type == "test_method":
        return "Test method"
    if entity.entity_type == "measurement":
        return "Measurement"
    return entity.entity_type.replace("_", " ").title()


def _formal_entity_sort_key(entity: FormalLiteratureEntity) -> tuple[object, ...]:
    """Sort formal evidence by process order and then by stable semantic identity."""

    payload = entity.payload
    if entity.entity_type == "procedure_step":
        sequence = _sequence_number(payload)
        return (
            0 if sequence is not None else 1,
            sequence if sequence is not None else float("inf"),
            entity.entity_id,
        )
    semantic_name = str(
        entity.canonical_field_code
        or payload.get("canonical_property_code")
        or payload.get("material_name_canonical")
        or payload.get("material_name_raw")
        or payload.get("property_name")
        or ""
    ).casefold()
    return (semantic_name, entity.entity_id)


def _sequence_number(payload: dict[str, object]) -> float | None:
    value = payload.get("sequence", payload.get("step_order"))
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return None
    return None


def _value_suffix(value: object, unit: object) -> str:
    if value is None:
        return ""
    return f" = {value}{f' {unit}' if unit else ''}"


def _json_dict(raw: str) -> dict[str, object]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _json_string_list(raw: str) -> list[str]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _numeric_value(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return float(value)
    return None


def _ensure_visible_citations(conclusion: str, source_ids: set[str]) -> str:
    missing = [
        source_id
        for source_id in sorted(source_ids)
        if f"[{source_id}]" not in conclusion and f"[{source_id}#" not in conclusion
    ]
    if not missing:
        return conclusion
    markers = " ".join(f"[{source_id}]" for source_id in missing)
    return f"{conclusion.rstrip()}\n\nEvidence: {markers}"


def _answer_citation_label(citation: AnswerCitation) -> str:
    """Return the precise label exposed to the generation contract."""

    if not citation.chunk_id:
        return citation.source_id
    return f"{citation.source_id}#{citation.chunk_id.rsplit(':', 1)[-1]}"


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
    experiment_text = "\n".join(f"- {item}" for item in experiments) or (
        "- No structured experiment evidence was requested or retrieved for this route."
    )
    literature_text = "\n".join(f"- {item}" for item in literature) or (
        "- No indexed literature evidence was requested or retrieved for this route."
    )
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
        f"## Structured evidence from reviewed records\n{experiment_text}\n\n"
        f"## Evidence from indexed literature\n{literature_text}\n\n"
        f"## Conflicting or missing evidence\n{missing}\n\n"
        f"## Suggested verification\n{verification_text}\n\n"
        f"## Sources\n{source_text}"
    )


def _quote(text: str, limit: int = 360) -> str:
    normalized = " ".join(text.split())
    return normalized if len(normalized) <= limit else f"{normalized[: limit - 1]}…"


def _optional_int(value: object) -> int | None:
    return int(value) if isinstance(value, int | float) else None
