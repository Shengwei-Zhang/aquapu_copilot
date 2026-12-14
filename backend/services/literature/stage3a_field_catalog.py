"""Dynamic Stage 3A allowed-field catalogs and material-aware mapping helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass

from backend.domain.pu_literature_fields import (
    PU_FIELD_REGISTRY,
    FieldDefinition,
    StorageCategory,
)
from backend.domain.unified_extraction_schemas import ValueBasis

# Pseudo "field codes" that are actually value-basis / unit semantics.
VALUE_BASIS_PSEUDO_CODES: dict[str, ValueBasis | None] = {
    "mole_ratio": ValueBasis.MOLAR,
    "molar_ratio": ValueBasis.MOLAR,
    "mole_percent": ValueBasis.MOLAR,
    "mol_percent": ValueBasis.MOLAR,
    "mol_%": ValueBasis.MOLAR,
    "wt_percent": ValueBasis.MASS,
    "weight_percent": ValueBasis.MASS,
    "mass_percent": ValueBasis.MASS,
    "phr": ValueBasis.PHR,
    "monomer_loading": None,
}

# Material/header token → formulation field. Not a global mole_ratio alias.
_MATERIAL_FIELD_MAP: dict[str, str] = {
    "ptmg": "formulation.polyol",
    "ptmeg": "formulation.polyol",
    "ppg": "formulation.polyol",
    "polyol": "formulation.polyol",
    "h12mdi": "formulation.diisocyanate_polyisocyanate",
    "ipdi": "formulation.diisocyanate_polyisocyanate",
    "ddi": "formulation.diisocyanate_polyisocyanate",
    "mdi": "formulation.diisocyanate_polyisocyanate",
    "tdi": "formulation.diisocyanate_polyisocyanate",
    "isocyanate": "formulation.diisocyanate_polyisocyanate",
    "dmpa": "formulation.internal_emulsifier",
    "dmba": "formulation.internal_emulsifier",
    "tea": "formulation.neutralizer",
    "triethylamine": "formulation.neutralizer",
    "eda": "formulation.chain_extender",
    "ethylenediamine": "formulation.chain_extender",
    "bdo": "formulation.chain_extender",
    "mla": "formulation.chain_extender",
    "lignin": "formulation.additive_filler_nanoparticle",
}

_PROCEDURE_ALIASES: dict[str, str] = {
    "cure_temperature": "process.curing_drying",
    "curing_temperature": "process.curing_drying",
    "drying": "process.curing_drying",
    "prepolymer": "process.synthesis_prepolymerization",
    "prepolymerization": "process.synthesis_prepolymerization",
    "neutralization": "process.neutralization",
    "dispersion": "process.dispersion",
    "chain_extension": "process.chain_extension",
    "coating": "process.coating",
}


@dataclass(frozen=True, slots=True)
class AllowedFieldEntry:
    code: str
    label_en: str
    label_zh: str
    storage_category: str
    value_type: str
    canonical_unit: str | None
    notes: str | None
    material_roles: list[str]
    value_basis_examples: list[str]
    positive_examples: list[str]
    confusing_counterexamples: list[str]


def allowed_field_codes(category: StorageCategory) -> frozenset[str]:
    return frozenset(
        code
        for code, definition in PU_FIELD_REGISTRY.items()
        if definition.storage_category == category
    )


def _roles_for(code: str) -> list[str]:
    mapping = {
        "formulation.polyol": ["polyol", "PTMG", "PPG"],
        "formulation.diisocyanate_polyisocyanate": ["diisocyanate", "H12MDI", "IPDI", "MDI"],
        "formulation.internal_emulsifier": ["DMPA", "DMBA", "internal emulsifier"],
        "formulation.chain_extender": ["EDA", "BDO", "MLA", "chain extender"],
        "formulation.neutralizer": ["TEA", "neutralizer"],
        "formulation.additive_filler_nanoparticle": ["filler", "nanoparticle", "additive"],
        "formulation.nco_oh_ratio.reported": ["reported NCO/OH"],
    }
    return mapping.get(code, [])


def _basis_examples(code: str) -> list[str]:
    if code.startswith("formulation."):
        return ["molar", "mass", "phr", "as_reported"]
    return ["as_reported"]


def _positives(code: str) -> list[str]:
    examples = {
        "formulation.polyol": ["PTMG amount in composition table"],
        "formulation.diisocyanate_polyisocyanate": ["H12MDI mole amount"],
        "formulation.internal_emulsifier": ["DMPA loading"],
        "formulation.chain_extender": ["EDA or MLA chain-extender amount"],
        "formulation.neutralizer": ["TEA neutralization amount"],
        "process.curing_drying": ["film dried/cured at stated temperature"],
    }
    return examples.get(code, [])


def _counterexamples(code: str) -> list[str]:
    return [
        "Do not use mole_ratio / mole_percent / monomer_loading as field codes",
        "mol%, molar ratio, wt%, phr belong in value_basis or raw_unit",
        f"Do not invent codes outside the allowed list for {code.rsplit('.', 1)[0]}",
    ]


def build_allowed_field_catalog(category: StorageCategory) -> list[AllowedFieldEntry]:
    entries: list[AllowedFieldEntry] = []
    for code in sorted(allowed_field_codes(category)):
        definition: FieldDefinition = PU_FIELD_REGISTRY[code]
        entries.append(
            AllowedFieldEntry(
                code=definition.code,
                label_en=definition.label_en,
                label_zh=definition.label_zh,
                storage_category=definition.storage_category.value,
                value_type=definition.value_type.value,
                canonical_unit=definition.canonical_unit,
                notes=definition.notes,
                material_roles=_roles_for(code),
                value_basis_examples=_basis_examples(code),
                positive_examples=_positives(code),
                confusing_counterexamples=_counterexamples(code),
            )
        )
    return entries


def catalog_prompt_block(category: StorageCategory) -> str:
    lines = [
        "Allowed canonical_field_code values (exact match only):",
        "If none fits, set canonical_field_code=null and fill unmapped_concept + unmapped_reason.",
        "canonical_field_code = what the fact is; value_basis = how the number is expressed;",
        "raw_unit = source unit; material_name_raw = which material the value belongs to.",
        "mol%, molar ratio, wt%, phr are NOT substitutes for material/formulation field codes.",
        "",
    ]
    for entry in build_allowed_field_catalog(category):
        lines.append(
            f"- {entry.code}: {entry.label_en} / {entry.label_zh}"
            f" | roles={entry.material_roles or ['n/a']}"
            f" | value_basis_examples={entry.value_basis_examples}"
            f" | +ex={entry.positive_examples or ['n/a']}"
            f" | -ex={entry.confusing_counterexamples[:2]}"
        )
    return "\n".join(lines)


def normalize_material_token(value: str | None) -> str:
    if not value:
        return ""
    token = value.strip().casefold()
    token = token.replace("−", "-")
    token = re.sub(r"[^a-z0-9]+", "", token)
    return token


def is_value_basis_pseudo_code(code: str | None) -> bool:
    if not code:
        return False
    key = code.strip().casefold().replace(" ", "_").replace("-", "_")
    return key in VALUE_BASIS_PSEUDO_CODES


def infer_value_basis_from_pseudo(code: str | None) -> ValueBasis | None:
    if not code:
        return None
    key = code.strip().casefold().replace(" ", "_").replace("-", "_")
    return VALUE_BASIS_PSEUDO_CODES.get(key)


def printed_material_field(header: str) -> str | None:
    """Resolve explicit ingredient headers only when every material has the same role."""
    material = re.sub(
        r"\s*(?:质\s*量|体\s*积|(?i:mass|volume))?\s*/\s*(?:mg|g|mL)\s*$", "", header
    )
    return _MATERIAL_FIELD_MAP.get(material.strip().casefold())


def map_material_to_formulation_field(
    *,
    material_name_raw: str | None,
    header_path: list[str] | None = None,
) -> str | None:
    tokens = [normalize_material_token(material_name_raw)]
    for item in header_path or []:
        tokens.append(normalize_material_token(item))
        # Split composites like EDA/MLA
        for part in re.split(r"[/|,;]", item or ""):
            tokens.append(normalize_material_token(part))
    for token in tokens:
        if not token:
            continue
        if token in _MATERIAL_FIELD_MAP:
            return _MATERIAL_FIELD_MAP[token]
        for key, field in _MATERIAL_FIELD_MAP.items():
            if key in token or token in key:
                return field
    return None


def resolve_formulation_field_selection(
    *,
    model_field_code: str | None,
    material_name_raw: str | None,
    header_path: list[str] | None,
    value_basis: ValueBasis | None,
    raw_unit: str | None,
) -> tuple[str | None, ValueBasis | None, str | None, str]:
    """Return (field_code, value_basis, unmapped_concept, disposition_hint).

    disposition_hint is one of:
    mapped_existing_field, value_basis_or_unit_not_field_code,
    evidence_valid_but_unresolved, genuine_dictionary_gap
    """

    allowed = allowed_field_codes(StorageCategory.FORMULATION_FACT)
    basis = value_basis
    unit_l = (raw_unit or "").casefold()
    if "mol" in unit_l and "%" in unit_l and basis in {None, ValueBasis.AS_REPORTED}:
        basis = ValueBasis.MOLAR
    if model_field_code and model_field_code in allowed:
        return model_field_code, basis or ValueBasis.AS_REPORTED, None, "mapped_existing_field"

    pseudo = is_value_basis_pseudo_code(model_field_code)
    if pseudo:
        inferred = infer_value_basis_from_pseudo(model_field_code)
        if inferred is not None:
            basis = inferred
        mapped = map_material_to_formulation_field(
            material_name_raw=material_name_raw,
            header_path=header_path,
        )
        if mapped:
            return (
                mapped,
                basis or ValueBasis.MOLAR,
                model_field_code,
                "value_basis_or_unit_not_field_code",
            )
        return (
            None,
            basis,
            model_field_code or "unspecified_quantity_semantics",
            "evidence_valid_but_unresolved",
        )

    # Short aliases still allowed for true field names (polyol, etc.)
    if model_field_code:
        lowered = model_field_code.strip().casefold().replace(" ", "_").replace("-", "_")
        alias_target = {
            "polyol": "formulation.polyol",
            "chain_extender": "formulation.chain_extender",
            "isocyanate": "formulation.diisocyanate_polyisocyanate",
            "diisocyanate": "formulation.diisocyanate_polyisocyanate",
            "neutralizer": "formulation.neutralizer",
            "neutralizing_agent": "formulation.neutralizer",
            "internal_emulsifier": "formulation.internal_emulsifier",
            "catalyst": "formulation.catalyst",
            "solvent": "formulation.solvent",
            "crosslinker": "formulation.crosslinker",
            "nco_oh_ratio": "formulation.nco_oh_ratio.reported",
        }.get(lowered)
        if alias_target in allowed:
            return alias_target, basis or ValueBasis.AS_REPORTED, None, "mapped_existing_field"

    mapped = map_material_to_formulation_field(
        material_name_raw=material_name_raw,
        header_path=header_path,
    )
    if mapped:
        return mapped, basis or ValueBasis.AS_REPORTED, model_field_code, "mapped_existing_field"

    if model_field_code:
        return None, basis, model_field_code, "evidence_valid_but_unresolved"
    return None, basis, "missing_field_and_material", "evidence_valid_but_unresolved"


def resolve_procedure_field_selection(
    model_field_code: str | None,
) -> tuple[str | None, str | None]:
    allowed = allowed_field_codes(StorageCategory.PROCEDURE_STEP)
    if model_field_code and model_field_code in allowed:
        return model_field_code, None
    if model_field_code:
        key = model_field_code.strip().casefold().replace(" ", "_").replace("-", "_")
        alias = _PROCEDURE_ALIASES.get(key)
        if alias in allowed:
            return alias, None
        return None, model_field_code
    return None, None
