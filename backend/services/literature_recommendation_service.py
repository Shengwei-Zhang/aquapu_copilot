"""Evidence-first experimental baselines from active formal literature releases."""

from __future__ import annotations

import hashlib
import json
import unicodedata
from collections import defaultdict
from typing import Any

from backend.domain.formal_literature import FormalLiteratureEntity, FormalSampleSummary
from backend.domain.models import LiteratureEvidenceRecord
from backend.domain.recommendations import (
    LiteratureBaselineCandidate,
    LiteratureBaselineOptionsResponse,
    LiteratureBaselineRequest,
    LiteratureBaselineResponse,
    LiteratureBaselineSearchSuggestion,
    LiteratureEvidenceSnippet,
)
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.formal_literature_explorer import FormalLiteratureExplorerService

_COMMON_SUBSTRATES = (
    "PVC",
    "textile",
    "PET",
    "leather",
    "wood",
    "steel",
    "stainless steel",
    "aluminum",
    "glass",
    "PE",
    "PU",
    "paper",
)
_PREFERRED_SUBSTRATE_LABELS = {
    "pvc": "PVC",
    "pet": "PET",
    "pe": "PE",
    "pu": "PU",
    "psa": "PSA",
}


def literature_baseline_options(
    repository: LiteratureReleaseRepository,
) -> LiteratureBaselineOptionsResponse:
    """Build searchable form hints from active formal releases."""

    explorer = FormalLiteratureExplorerService(repository)
    samples = explorer.list_samples(offset=0, limit=500).items
    documents = sorted({item.document_id for item in samples})
    suggestions = [
        LiteratureBaselineSearchSuggestion(
            kind="document",
            label=f"Document · {document_id}",
            query=document_id,
            document_id=document_id,
        )
        for document_id in documents
    ]
    suggestions.extend(
        LiteratureBaselineSearchSuggestion(
            kind="sample",
            label=(
                f"Sample · {item.sample_code} · {item.document_id} · {item.sample_id}"
            ),
            query=item.sample_id,
            document_id=item.document_id,
            sample_id=item.sample_id,
        )
        for item in samples
    )

    observed: list[str] = []
    for release in repository.list_releases():
        if release.status != "released":
            continue
        for entity in repository.entities_for_release(release.release_id):
            if entity.entity_type != "test_method":
                continue
            pair = _json_object(entity.payload_json).get("substrate_pair")
            values = pair if isinstance(pair, list) else [pair]
            observed.extend(str(value).strip() for value in values if value)

    return LiteratureBaselineOptionsResponse(
        substrate_options=_stable_substrate_options(observed),
        search_suggestions=suggestions,
    )


def generate_literature_baselines(
    repository: LiteratureReleaseRepository,
    request: LiteratureBaselineRequest,
) -> LiteratureBaselineResponse:
    """Rank formal Samples without inventing missing formulation or performance data."""

    explorer = FormalLiteratureExplorerService(repository)
    all_samples = explorer.list_samples(offset=0, limit=500)
    eligible = explorer.list_samples(
        offset=0,
        limit=500,
        query=request.sample_query,
        availability="has_measurement" if request.require_measurement else None,
    ).items
    ranked = sorted(
        eligible,
        key=lambda item: (
            -_readiness_score(item),
            item.document_id,
            item.sample_code.casefold(),
            item.sample_id,
        ),
    )
    selected = _select_document_diverse(ranked, request.limit)
    candidates: list[LiteratureBaselineCandidate] = []
    for index, summary in enumerate(selected, start=1):
        detail = explorer.sample_detail(
            document_id=summary.document_id,
            sample_id=summary.sample_id,
        )
        if detail is None:
            continue
        evidence_ids = {
            evidence_id
            for entity in (
                *detail.formulation_facts,
                *detail.procedure_steps,
                *detail.test_methods,
                *detail.measurements,
            )
            for evidence_id in entity.evidence_ids
        }
        evidence_by_id = {
            item.evidence_id: item
            for item in repository.evidence_for_release(summary.release_id)
        }
        snippets, canonical_evidence_ids = _canonical_evidence_snippets(
            [
                evidence_by_id[evidence_id]
                for evidence_id in sorted(evidence_ids)
                if evidence_id in evidence_by_id
            ]
        )
        raw_evidence_anchor_count = sum(item.raw_anchor_count for item in snippets)
        pair = f"{request.substrate_a} / {request.substrate_b}"
        candidates.append(
            LiteratureBaselineCandidate(
                candidate_id=f"LIT-CAND-{index:03d}",
                document_id=summary.document_id,
                sample_id=summary.sample_id,
                sample_code=summary.sample_code,
                target_substrate_pair=pair,
                review_authority=summary.review_authority,
                readiness_score=_readiness_score(summary),
                formulation_facts=_canonicalize_entity_evidence(
                    detail.formulation_facts, canonical_evidence_ids
                ),
                procedure_steps=_canonicalize_entity_evidence(
                    detail.procedure_steps, canonical_evidence_ids
                ),
                test_methods=_canonicalize_entity_evidence(
                    detail.test_methods, canonical_evidence_ids
                ),
                measurements=_canonicalize_entity_evidence(
                    detail.measurements, canonical_evidence_ids
                ),
                evidence=snippets,
                raw_evidence_anchor_count=raw_evidence_anchor_count,
                evidence_aliases_folded=raw_evidence_anchor_count - len(snippets),
                missing_statuses=summary.missing_statuses,
                proposed_use=(
                    f"Use formal Sample {summary.sample_code} only as an evidence-backed "
                    f"baseline for a controlled transfer study on {pair}. Preserve reported "
                    "conditions and treat every missing quantity or step as unresolved."
                ),
                risk_flags=_risk_flags(summary.missing_statuses, pair),
            )
        )
    return LiteratureBaselineResponse(
        active_sample_count=all_samples.total,
        eligible_sample_count=len(eligible),
        candidates=candidates,
        search_method=(
            "Deterministic completeness ranking over active formal release/entity "
            "records, with document-diverse selection and verbatim evidence lineage."
        ),
        disclaimer=(
            "These are literature-derived experimental starting points, not performance "
            "predictions or complete formulation instructions. Missing values remain missing."
        ),
    )


def _readiness_score(summary: FormalSampleSummary) -> float:
    formulation = int(summary.formulation_fact_count > 0)
    procedure = int(summary.procedure_step_count > 0)
    method = int(summary.test_method_count > 0)
    measurement = int(summary.measurement_count > 0)
    return round((formulation + procedure + method + measurement) / 4, 3)


def _select_document_diverse(
    summaries: list[FormalSampleSummary],
    limit: int,
) -> list[FormalSampleSummary]:
    selected: list[FormalSampleSummary] = []
    used_documents: set[str] = set()
    for summary in summaries:
        document_id = summary.document_id
        if document_id in used_documents:
            continue
        selected.append(summary)
        used_documents.add(document_id)
        if len(selected) == limit:
            return selected
    for summary in summaries:
        if summary not in selected:
            selected.append(summary)
        if len(selected) == limit:
            break
    return selected


def _risk_flags(missing_statuses: list[str], target_pair: str) -> list[str]:
    flags = [f"Missing formal linkage: {status}." for status in missing_statuses]
    flags.append(
        f"The source does not establish transferability to {target_pair}; verify experimentally."
    )
    return flags


def _canonical_evidence_snippets(
    evidence: list[LiteratureEvidenceRecord],
) -> tuple[list[LiteratureEvidenceSnippet], dict[str, str]]:
    """Fold only anchors with the same locator and normalized verbatim quote."""

    groups: dict[str, list[LiteratureEvidenceRecord]] = defaultdict(list)
    for item in evidence:
        groups[_evidence_locator_key(item)].append(item)

    snippets: list[LiteratureEvidenceSnippet] = []
    canonical_ids: dict[str, str] = {}
    for locator_sha256, members in sorted(groups.items()):
        ordered = sorted(members, key=lambda item: item.evidence_id)
        representative = ordered[0]
        aliases = [item.evidence_id for item in ordered[1:]]
        for member in ordered:
            canonical_ids[member.evidence_id] = representative.evidence_id
        snippets.append(
            LiteratureEvidenceSnippet(
                evidence_id=representative.evidence_id,
                page_number=representative.page_number,
                table_id=representative.table_id,
                cell_ref=representative.cell_ref,
                source_quote=representative.source_quote,
                canonical_locator_sha256=locator_sha256,
                alias_evidence_ids=aliases,
                raw_anchor_count=len(ordered),
            )
        )
    return snippets, canonical_ids


def _evidence_locator_key(item: LiteratureEvidenceRecord) -> str:
    locator = _json_object(item.locator_json)
    source_checksum = locator.get("source_checksum")
    locator_identity: Any = source_checksum or locator
    quote = " ".join(unicodedata.normalize("NFC", item.source_quote).split())
    payload = {
        "document_id": item.document_id,
        "page_number": item.page_number,
        "table_id": item.table_id,
        "cell_ref": item.cell_ref,
        "locator": locator_identity,
        "source_quote": quote,
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _json_object(raw: str) -> dict[str, Any]:
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _stable_substrate_options(observed: list[str]) -> list[str]:
    by_identity: dict[str, str] = {}
    for value in (*_COMMON_SUBSTRATES, *observed):
        cleaned = " ".join(unicodedata.normalize("NFC", value).split())
        if not cleaned:
            continue
        identity = cleaned.casefold()
        preferred = _PREFERRED_SUBSTRATE_LABELS.get(identity, cleaned)
        by_identity.setdefault(identity, preferred)
    common_identities = [value.casefold() for value in _COMMON_SUBSTRATES]
    common = [by_identity.pop(identity) for identity in common_identities]
    return common + [by_identity[key] for key in sorted(by_identity)]


def _canonicalize_entity_evidence(
    entities: list[FormalLiteratureEntity],
    canonical_ids: dict[str, str],
) -> list[FormalLiteratureEntity]:
    return [
        entity.model_copy(
            update={
                "evidence_ids": sorted(
                    {
                        canonical_ids.get(evidence_id, evidence_id)
                        for evidence_id in entity.evidence_ids
                    }
                )
            }
        )
        for entity in entities
    ]
