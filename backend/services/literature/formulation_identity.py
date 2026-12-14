"""Bind a formulation ingredient to its own header and document-local definitions."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from backend.domain.unified_extraction_schemas import (
    CanonicalEvidenceLocator,
    EvidenceAnchor,
    EvidenceLocatorType,
    VerifiedChemicalIdentity,
)
from backend.services.literature.stage3a_field_catalog import printed_material_field
from backend.services.literature.stage3a_validation import ValidationContext
from backend.services.material_normalization import resolve_material_identity

_AMOUNT_SUFFIX = re.compile(r"\s*(?:质\s*量|体\s*积|(?i:mass|volume))?\s*/\s*(?:mg|g|mL)\s*$")
_MOLAR_MASS = re.compile(
    r"\bM\s*[_ₙ]?\s*n\s*=\s*(\d+(?:\s+\d{3})*(?:\.\d+)?)\s*g\s*/\s*mol\b",
    re.IGNORECASE,
)
_EXCLUDED_ROLES = {
    "abstract",
    "introduction_background",
    "thesis_literature_review",
    "reference",
    "conclusion_secondary_summary",
    "irrelevant",
    "patent_claims",
}


def _text(value: str) -> str:
    return unicodedata.normalize("NFKC", value).replace("－", "-").strip()


def source_definition_spans(
    document_id: str, source_hash: str, artifacts: dict[str, Any]
) -> dict[str, EvidenceAnchor]:
    """Recover exact quote and page from frozen chunk spans; ignore ambiguous boundaries."""
    anchors = {}
    for chunk in artifacts.get("chunks", []):
        if (
            chunk.get("document_id") != document_id
            or chunk.get("source_hash") != source_hash
            or chunk.get("source_table_ids")
            or _EXCLUDED_ROLES.intersection(chunk.get("section_roles", []))
        ):
            continue
        spans = chunk.get("source_spans", [])
        parts = chunk.get("text", "").split("\n\n")
        if len(parts) != len(spans):
            continue
        for span, quote in zip(spans, parts, strict=True):
            if len(quote) != span["character_end"] - span["character_start"]:
                continue
            key = span["evidence_id"]
            anchors[key] = EvidenceAnchor(
                document_id=document_id,
                evidence_id=key,
                pdf_page_index=span.get("pdf_page_index") or 0,
                source_quote=quote,
                evidence_method="stage2_source_span",
                canonical_locator=CanonicalEvidenceLocator(
                    locator_type=EvidenceLocatorType.SOURCE_BLOCK,
                    source_block_id=span["source_block_id"],
                    source_page_id=span.get("source_page_id"),
                    pdf_page_index=span.get("pdf_page_index"),
                    character_start=span["character_start"],
                    character_end=span["character_end"],
                ),
            )
    return anchors


def resolve_formulation_identity(
    raw: str,
    field_code: str,
    evidence_ids: list[str],
    ctx: ValidationContext,
    source_spans: dict[str, EvidenceAnchor],
) -> tuple[str | None, VerifiedChemicalIdentity | None]:
    name = _AMOUNT_SUFFIX.sub("", _text(raw)).strip()
    if not name:
        return None, None
    role = printed_material_field(name)
    if role and role != field_code:
        return None, None
    token = rf"(?<![A-Za-z0-9]){re.escape(name)}(?![A-Za-z0-9])"
    # A candidate's own evidence must name this ingredient. A mention elsewhere
    # cannot attach a structure to an ungrounded formulation fact.
    cited = [
        key
        for key in evidence_ids
        if (item := ctx.evidence.get(key))
        and item.document_id == ctx.document_id
        and re.search(token, _text(item.text), re.IGNORECASE)
    ]
    if not cited:
        return None, None
    definitions: dict[str, list[str]] = {}
    masses: dict[float, list[str]] = {}
    grades: dict[str, list[str]] = {}
    if re.fullmatch(r"[A-Z][A-Z0-9-]{1,12}", name):
        for key, anchor in source_spans.items():
            if anchor.document_id != ctx.document_id:
                continue
            quote = _text(anchor.source_quote or "")
            for m in re.finditer(rf"\(\s*{re.escape(name)}\s*\)", quote):
                # Keep punctuation inside chemical names, e.g. 1,4-butanediol.
                prefix = re.split(r"[;；、:：。()]", quote[: m.start()])[-1]
                label = re.sub(r"\s+", " ", prefix).strip()
                # m(DDI) and /m(IPDI) are algebraic expressions, even when the
                # paragraph starts with a description of a different reagent.
                label = re.sub(r"^(?:and\s+|随着)", "", label, flags=re.IGNORECASE)
                if label and not re.search(r"(?:^|[\s/,\u4e00-\u9fff])m$", label):
                    keys = [key]
                    # In two-column PDFs the polymer prefix can end the previous page.
                    # Join only a unique, explicitly coordinated prefix, and require
                    # the reconstructed expansion to match the reference registry.
                    if (
                        quote.startswith(label)
                        and resolve_material_identity(name, expanded_name=label).identity_kind
                        == "unresolved"
                        and resolve_material_identity(
                            name, expanded_name="聚" + label
                        ).identity_kind
                        == "polymer"
                    ):
                        previous = [
                            eid
                            for eid, part in source_spans.items()
                            if part.document_id == ctx.document_id
                            and part.pdf_page_index + 1 == anchor.pdf_page_index
                            and re.search(r"(?:和|及|与)聚\s*$", part.source_quote or "")
                        ]
                        if len(previous) == 1:
                            label = "聚" + label
                            keys.extend(previous)
                    definitions.setdefault(label, []).extend(keys)
            for m in re.finditer(rf"{token}\s*[:：]\s*([^;；。]*)", quote):
                description = m.group(1)
                if grade := re.match(r"(工业级|分析纯|试剂级|industrial grade)\b", description):
                    grades.setdefault(grade.group(), []).append(key)
                if mn := _MOLAR_MASS.search(description):
                    mass = float("".join(mn[1].split()))
                    if mass > 0:
                        masses.setdefault(mass, []).append(key)
    identity = resolve_material_identity(name)
    if definitions:
        declared = [resolve_material_identity(name, expanded_name=d) for d in definitions]
        if len({i.canonical_name for i in declared}) != 1 or any(
            i.identity_kind == "unresolved" for i in declared
        ):
            return None, None
        identity = declared[0]
        cited.extend(k for keys in definitions.values() for k in keys)
    if identity.identity_kind == "unresolved":
        return None, None
    if identity.role:
        expected_role = (
            "diisocyanate_polyisocyanate"
            if identity.role == "diisocyanate"
            else identity.role.value
        )
        if field_code != f"formulation.{expected_role}":
            return None, None
    mn_value = (
        next(iter(masses)) if identity.identity_kind == "polymer" and len(masses) == 1 else None
    )
    grade_value = next(iter(grades)) if len(grades) == 1 else None
    if mn_value is not None:
        cited.extend(masses[mn_value])
    if grade_value:
        cited.extend(grades[grade_value])
    return identity.canonical_name, VerifiedChemicalIdentity(
        identity_kind=identity.identity_kind,
        smiles=identity.smiles,
        pubchem_cid=identity.pubchem_cid,
        inchikey=identity.inchikey,
        repeat_unit_smiles=identity.repeat_unit_smiles,
        end_groups=identity.end_groups,
        number_average_molar_mass_g_mol=mn_value,
        grade_as_reported=grade_value,
        verified=bool(identity.verification_source),
        verification_source=identity.verification_source,
        verification_evidence_ids=list(dict.fromkeys(cited)),
        needs_review=identity.needs_review,
    )
