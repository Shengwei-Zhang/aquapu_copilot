"""Registry-only material normalization."""

from pathlib import Path

import pytest

from backend.services.material_normalization import MaterialNormalizer, resolve_material_identity


def test_material_name_normalization_matches_abbreviation_and_rejects_unknown() -> None:
    normalizer = MaterialNormalizer.from_csv(Path("data/registry/material_dictionary.csv"))
    assert normalizer.normalize("IPDI").canonical_name == "isophorone diisocyanate"
    unknown = normalizer.normalize("Imaginary Polyol X-999")
    assert unknown.canonical_name is None
    assert unknown.needs_review


@pytest.mark.parametrize(
    ("material", "expansion", "cid", "inchikey"),
    [
        ("IPDI", None, 169132, "NIMLQBUJDJZYEJ-UHFFFAOYSA-N"),
        ("BDO", "1，4－丁二醇", 8064, "WERYXYBDKMZEQL-UHFFFAOYSA-N"),
        ("TEA", "三乙胺", 8471, "ZMANZCXQSJIPKH-UHFFFAOYSA-N"),
        ("EDA", "乙二胺", 3301, "PIICEJLVQHRZGT-UHFFFAOYSA-N"),
        ("DMPA", "二羟甲基丙酸", 78501, "PTBDIHRZYDMNKB-UHFFFAOYSA-N"),
    ],
)
def test_verified_structure_reconciles_alias_and_reference(
    material: str, expansion: str | None, cid: int, inchikey: str
) -> None:
    identity = resolve_material_identity(material, expanded_name=expansion)
    assert identity.pubchem_cid == cid and identity.inchikey == inchikey
    assert identity.verification_source == f"https://pubchem.ncbi.nlm.nih.gov/compound/{cid}"
    assert identity.smiles and identity.identity_kind == "small_molecule"
    assert not identity.needs_review


@pytest.mark.parametrize(
    ("material", "expansion"),
    [("TEA", None), ("TEA", "三乙醇胺"), ("IPDI", "HDI"), ("丁二醇", None), ("MDI", None)],
)
def test_ambiguous_material_does_not_acquire_a_structure(
    material: str, expansion: str | None
) -> None:
    result = resolve_material_identity(material, expanded_name=expansion)
    assert result.identity_kind == "unresolved"
    assert result.smiles is None and result.pubchem_cid is None and result.needs_review


def test_polymer_repeat_unit_and_industrial_grade_are_distinct_from_small_molecules() -> None:
    polyol = resolve_material_identity("PTMG")
    assert polyol.identity_kind == "polymer" and polyol.repeat_unit_smiles == "[*]CCCCO[*]"
    assert polyol.smiles is None and polyol.end_groups and polyol.verification_source
    ddi = resolve_material_identity("DDI")
    assert ddi.identity_kind == "industrial_material" and ddi.needs_review
    assert ddi.smiles is None and ddi.repeat_unit_smiles is None
