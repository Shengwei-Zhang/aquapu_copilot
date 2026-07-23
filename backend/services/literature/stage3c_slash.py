"""Slash expression classification and optional split for Stage 3C."""

from __future__ import annotations

import re
from typing import Any

from backend.domain.literature_stage3c import (
    SlashClassification,
    SlashDispositionStatus,
    SlashExpressionDisposition,
    SlashExpressionProposal,
)
from backend.domain.unified_extraction_schemas import (
    FormulationFact,
    NormalizationStatus,
    ValueBasis,
)
from backend.services.literature.stage3b_validation import (
    normalize_sample_code,
    stable_id,
)

_SLASH_RE = re.compile(
    r"^\s*(?P<left>[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*/\s*"
    r"(?P<right>[-+]?(?:\d+\.\d+|\d+)(?:[eE][-+]?\d+)?)\s*$"
)


def parse_slash_value(raw: object | None) -> tuple[float, float] | None:
    if raw is None:
        return None
    match = _SLASH_RE.fullmatch(str(raw).strip())
    if not match:
        return None
    return float(match.group("left")), float(match.group("right"))


def classify_slash_deterministic(row: dict[str, Any]) -> SlashExpressionProposal:
    payload = row.get("raw_payload") or {}
    material = str(payload.get("material_name_raw") or "")
    raw = payload.get("raw_value")
    parsed = parse_slash_value(raw)
    evidence_ids = list(row.get("evidence_ids") or payload.get("evidence_ids") or [])
    if "/" in material and parsed is not None:
        left_m, right_m = [part.strip() for part in material.split("/", 1)]
        return SlashExpressionProposal(
            candidate_id=str(row["candidate_id"]),
            classification=SlashClassification.PAIRED_MOLE_RATIO_COMPONENTS,
            left_material=left_m,
            right_material=right_m,
            left_value=parsed[0],
            right_value=parsed[1],
            accept_split=True,
            reason="Header material pair with numeric slash mole-ratio components.",
            evidence_ids=evidence_ids,
        )
    if parsed is not None:
        return SlashExpressionProposal(
            candidate_id=str(row["candidate_id"]),
            classification=SlashClassification.AMBIGUOUS_COMPOUND,
            left_value=parsed[0],
            right_value=parsed[1],
            accept_split=False,
            reason="Numeric slash without clear paired materials.",
            evidence_ids=evidence_ids,
        )
    return SlashExpressionProposal(
        candidate_id=str(row["candidate_id"]),
        classification=SlashClassification.NOT_A_RATIO,
        accept_split=False,
        reason="Value is not a numeric slash expression.",
        evidence_ids=evidence_ids,
    )


def apply_slash_dispositions(
    *,
    document_id: str,
    rows: list[dict[str, Any]],
    proposals: list[SlashExpressionProposal],
    sample_code_to_id: dict[str, str],
    field_code: str = "formulation.chain_extender",
) -> tuple[list[SlashExpressionDisposition], list[FormulationFact]]:
    by_id = {item.candidate_id: item for item in proposals}
    dispositions: list[SlashExpressionDisposition] = []
    split_facts: list[FormulationFact] = []

    for row in rows:
        candidate_id = str(row["candidate_id"])
        # Explicit ambiguous cross-pack (non-slash) stays quarantined.
        issues = [str(x) for x in (row.get("issue_codes") or [])]
        disposition_hint = str(row.get("stage3b_disposition") or "")
        if disposition_hint == "cross_pack_ambiguous" or (
            "cross_pack_resolution_required" in issues
            and parse_slash_value((row.get("raw_payload") or {}).get("raw_value")) is None
        ):
            dispositions.append(
                SlashExpressionDisposition(
                    disposition_id=stable_id("SLD", candidate_id),
                    document_id=document_id,
                    candidate_id=candidate_id,
                    classification=SlashClassification.AMBIGUOUS_COMPOUND,
                    status=SlashDispositionStatus.QUARANTINED,
                    material_name_raw=(row.get("raw_payload") or {}).get(
                        "material_name_raw"
                    ),
                    raw_value_text=str((row.get("raw_payload") or {}).get("raw_value")),
                    evidence_ids=list(row.get("evidence_ids") or []),
                    reason="cross_pack_ambiguous retained quarantined",
                )
            )
            continue

        proposal = by_id.get(candidate_id) or classify_slash_deterministic(row)
        payload = row.get("raw_payload") or {}
        sample_id = None
        if row.get("resolved_sample_id"):
            sample_id = str(row["resolved_sample_id"])
        sample_code = proposal.sample_code or row.get("resolved_sample_hint")
        if sample_id is None and sample_code:
            sample_id = sample_code_to_id.get(normalize_sample_code(str(sample_code)))

        accept = (
            proposal.accept_split
            and proposal.classification
            == SlashClassification.PAIRED_MOLE_RATIO_COMPONENTS
            and proposal.left_material
            and proposal.right_material
            and proposal.left_value is not None
            and proposal.right_value is not None
            and sample_id is not None
        )
        if not accept:
            dispositions.append(
                SlashExpressionDisposition(
                    disposition_id=stable_id("SLD", candidate_id),
                    document_id=document_id,
                    candidate_id=candidate_id,
                    classification=proposal.classification,
                    status=SlashDispositionStatus.QUARANTINED,
                    material_name_raw=payload.get("material_name_raw"),
                    raw_value_text=str(payload.get("raw_value")),
                    left_material=proposal.left_material,
                    right_material=proposal.right_material,
                    left_value=proposal.left_value,
                    right_value=proposal.right_value,
                    sample_id=sample_id,
                    evidence_ids=list(proposal.evidence_ids or row.get("evidence_ids") or []),
                    reason=proposal.reason or "slash_not_split",
                )
            )
            continue

        left_id = stable_id("FACT", candidate_id, "left")
        right_id = stable_id("FACT", candidate_id, "right")
        evidence_ids = list(proposal.evidence_ids or row.get("evidence_ids") or [])
        unit = payload.get("raw_unit") or "mole ratio"
        left_fact = FormulationFact(
            fact_id=left_id,
            document_id=document_id,
            sample_id=sample_id,
            canonical_field_code=field_code,
            material_name_raw=proposal.left_material,
            raw_value=proposal.left_value,
            raw_unit=unit,
            value_basis=ValueBasis.MOLAR,
            evidence_ids=evidence_ids,
            normalization_status=NormalizationStatus.NORMALIZED,
            normalized_value=proposal.left_value,
            normalized_unit=unit,
        )
        right_fact = FormulationFact(
            fact_id=right_id,
            document_id=document_id,
            sample_id=sample_id,
            canonical_field_code=field_code,
            material_name_raw=proposal.right_material,
            raw_value=proposal.right_value,
            raw_unit=unit,
            value_basis=ValueBasis.MOLAR,
            evidence_ids=evidence_ids,
            normalization_status=NormalizationStatus.NORMALIZED,
            normalized_value=proposal.right_value,
            normalized_unit=unit,
        )
        split_facts.extend([left_fact, right_fact])
        dispositions.append(
            SlashExpressionDisposition(
                disposition_id=stable_id("SLD", candidate_id),
                document_id=document_id,
                candidate_id=candidate_id,
                classification=proposal.classification,
                status=SlashDispositionStatus.SPLIT_PROMOTED,
                material_name_raw=payload.get("material_name_raw"),
                raw_value_text=str(payload.get("raw_value")),
                left_material=proposal.left_material,
                right_material=proposal.right_material,
                left_value=proposal.left_value,
                right_value=proposal.right_value,
                sample_id=sample_id,
                split_fact_ids=[left_id, right_id],
                evidence_ids=evidence_ids,
                reason=proposal.reason,
            )
        )
    return dispositions, split_facts
