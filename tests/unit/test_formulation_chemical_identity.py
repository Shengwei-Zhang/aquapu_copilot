"""Source binding for a registry identity in a formulation fact."""

import pytest

from backend.domain.unified_extraction_schemas import EvidenceAnchor
from backend.services.literature.formulation_identity import resolve_formulation_identity
from backend.services.literature.stage3a_validation import EvidenceRecord, ValidationContext


def _context(text: str) -> ValidationContext:
    return ValidationContext(
        document_id="doc",
        evidence={"header": EvidenceRecord("header", "doc", text)},
        pack_scopes={},
        pack_evidence={},
        table_types={},
        stage2_sample_names=set(),
        adjacent_pack_evidence={},
    )


def _span(text: str, document: str = "doc") -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id="definition",
        document_id=document,
        source_quote=text,
        pdf_page_index=1,
        evidence_method="stage2_source_span",
    )


def test_tea_cites_its_column_and_document_definition() -> None:
    name, identity = resolve_formulation_identity(
        "TEA 体 积/mL",
        "formulation.neutralizer",
        ["header"],
        _context("TEA 体 积/mL"),
        {"definition": _span("三乙胺（TEA）、乙二胺（EDA）")},
    )
    assert name and identity and identity.pubchem_cid == 8471
    assert identity.smiles and identity.verification_evidence_ids == ["header", "definition"]


@pytest.mark.parametrize(
    ("context", "role", "declaration", "document"),
    [
        ("TEA 体 积/mL", "formulation.neutralizer", "三乙胺（TEA）", "other_doc"),
        ("BDO", "formulation.neutralizer", "三乙胺（TEA）", "doc"),
        ("TEA 体 积/mL", "formulation.chain_extender", "三乙胺（TEA）", "doc"),
        ("TEA 体 积/mL", "formulation.neutralizer", "三乙胺（TEA）；三乙醇胺（TEA）", "doc"),
    ],
)
def test_ambiguous_or_ungrounded_short_name_stays_unresolved(
    context: str, role: str, declaration: str, document: str
) -> None:
    _, identity = resolve_formulation_identity(
        "TEA", role, ["header"], _context(context), {"definition": _span(declaration, document)}
    )
    assert identity is None


def test_polymer_molar_mass_uses_the_source_material_clause() -> None:
    _, identity = resolve_formulation_identity(
        "PTMEG",
        "formulation.polyol",
        ["header"],
        _context("PTMEG"),
        {"definition": _span("PTMEG: 工业级，M n = 2 000 g /mol；PPG: M n = 4 000 g/mol")},
    )
    assert identity and identity.number_average_molar_mass_g_mol == 2000
    assert identity.grade_as_reported == "工业级"
    assert identity.identity_kind == "polymer" and identity.smiles is None


def test_explicit_definition_overrides_familiar_abbreviation() -> None:
    _, identity = resolve_formulation_identity(
        "IPDI",
        "formulation.diisocyanate_polyisocyanate",
        ["header"],
        _context("IPDI"),
        {"definition": _span("An unrelated industrial additive (IPDI)")},
    )
    assert identity is None
