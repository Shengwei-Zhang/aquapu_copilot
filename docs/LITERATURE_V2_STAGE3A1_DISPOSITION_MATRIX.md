# Stage 3A.1 Disposition Matrix — LIT-1424950D5CED (pre-rerun audit)

Source: Stage 3A v1.0 pilot artifacts (`validated=70`, `dropped=45`).
This matrix assigns every dropped candidate a proposed disposition **before** the
3A.1 re-pilot. No global blind aliases were used for `mole_ratio`,
`mole_percent`, or `monomer_loading`.

## Summary

| Proposed disposition | Count | Notes |
| --- | ---: | --- |
| `value_basis_or_unit_not_field_code` → map via material/header | 39 | All formulation `unknown_field_code` |
| `hallucinated_or_evidence_invalid` | 5 | Procedure `value_not_in_evidence` |
| `mapped_existing_field` (alias) | 1 | `cure_temperature` → `process.curing_drying` |
| **Total** | **45** | |

No `genuine_dictionary_gap` requiring `pu-literature-fields-v1.1` was identified:
every mole-ratio / mole-percent / monomer-loading row is expressible as an
existing formulation field + material identity + value_basis/raw_unit.

## Formulation (39)

### Pattern A — `mole_ratio` + material (30)

| Material | Model code | Role signal | Target field | Value basis | Disposition |
| --- | --- | --- | --- | --- | --- |
| PTMG | mole_ratio | polyol name | `formulation.polyol` | molar | value_basis_or_unit_not_field_code |
| H12MDI | mole_ratio | diisocyanate | `formulation.diisocyanate_polyisocyanate` | molar | value_basis_or_unit_not_field_code |
| DMPA | mole_ratio | internal emulsifier | `formulation.internal_emulsifier` | molar | value_basis_or_unit_not_field_code |
| TEA | mole_ratio | neutralizer | `formulation.neutralizer` | molar | value_basis_or_unit_not_field_code |
| EDA | mole_ratio | chain extender | `formulation.chain_extender` | molar | value_basis_or_unit_not_field_code |
| MLA | mole_ratio | chain extender / lignin monomer | `formulation.chain_extender` | molar | value_basis_or_unit_not_field_code |

Raw units remain `mole ratio`. Counts appear across WBPU/MLA-0…4 composition rows.

### Pattern B — `mole_percent` + MLA (5)

| Material | Model code | Raw unit | Target field | Value basis | Disposition |
| --- | --- | --- | --- | --- | --- |
| MLA | mole_percent | mol % | `formulation.chain_extender` | molar | value_basis_or_unit_not_field_code |

Values: 0.0 / 1.39 / 2.78 / 4.63 / 6.48 mol %. These are quantity-semantics
labels, not field codes.

### Pattern C — `monomer_loading` + MLA (4)

| Material | Model code | Header/role | Target field | Disposition |
| --- | --- | --- | --- | --- |
| MLA | monomer_loading | MLA loading / mol % | `formulation.chain_extender` | value_basis_or_unit_not_field_code |

If material/header were missing, disposition would be
`evidence_valid_but_unresolved` (`status=unmapped`), not dropped.

## Procedure (6)

| # | Model field | Drop reason | Proposed disposition | Notes |
| --- | --- | --- | --- | --- |
| 1–5 | (none / process) | `value_not_in_evidence` | `hallucinated_or_evidence_invalid` | Keep `dropped` |
| 6 | `cure_temperature` | `unknown_field_code` | `mapped_existing_field` | Alias → `process.curing_drying` when evidence supports action/params |

## Forbidden mappings (explicitly rejected)

- `mole_ratio` → any single fixed formulation field
- `mole_percent` → any single fixed formulation field
- `monomer_loading` → any single fixed formulation field

Mapping requires material identity/role + header path + quantity semantics.

## Field dictionary decision

- Keep `pu-literature-fields-v1.0`
- Do **not** add `mole_ratio` / `mole_percent` / `monomer_loading` as codes
- No v1.1 proposal from this audit
