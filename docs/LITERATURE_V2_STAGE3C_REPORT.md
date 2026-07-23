# Literature V2 Stage 3C Report — Normalization Pilot

Pilot document: `LIT-1424950D5CED`
Status: **Stage 3C complete**
Stage 3B was **not** re-executed.

## Versions

| Item | Version |
| --- | --- |
| Stage 3C schema | `literature-stage3c-v1.0` |
| Stage 3C artifact | `corpus-v2-stage3c-v1.0` |
| Field dictionary | `pu-literature-fields-v1.0` (**unchanged**) |
| Routing policy | `ds-routing-v1.3` |
| Unit prompt | `literature-pu-unit-basis-normalization-v1` |
| Slash prompt | `literature-pu-slash-expression-classification-v1` |
| Chemistry audit prompt | `literature-pu-chemistry-derivation-audit-v1` |
| Formulas | `nco-oh-v1`, `hard-segment-mass-fraction-v1`, `theoretical-solids-v1`, `process-tr-view-v1` |

## Measurement ± audit

| Metric | Value |
| --- | ---: |
| Measurements before dedupe | 30 |
| Measurements after dedupe | **15** |
| Scalar + plus-minus pairs merged | **15** |
| Standalone uncertainty Measurements | **0** |
| Conflicts | 0 |

Finding: Stage 3B had incorrectly retained both a scalar Measurement (e.g. `32.0`)
and a plus-minus Measurement (`32 ± 0.2`) for the same sample/property/method.
Stage 3C collapsed each pair into one Measurement keeping the original `x ± y`
expression, `uncertainty`, `uncertainty_type` unresolved semantics
(`statistic=null`, no SD assumption).

All 15 formal measurements now carry `±` raw expressions.

## Slash dispositions

| Candidate | Classification | Status | Split |
| --- | --- | --- | --- |
| `CAND-FORM-F6FA8F621950D4D6` | paired_mole_ratio_components | **split_promoted** | EDA 0.014 / MLA 0.0 → WBPU/MLA-0 |
| `CAND-FORM-0EBF01D955219B97` | paired_mole_ratio_components | **split_promoted** | EDA 0.011 / MLA 0.003 → WBPU/MLA-1 |
| `CAND-FORM-735A84D34B958D74` | paired_mole_ratio_components | **split_promoted** | EDA 0.008 / MLA 0.006 → WBPU/MLA-2 |
| `CAND-FORM-F95737A0768403B8` | paired_mole_ratio_components | **split_promoted** | EDA 0.004 / MLA 0.01 → WBPU/MLA-3 |
| `CAND-FORM-6593F8D57DE97A98` | paired_mole_ratio_components | **split_promoted** | EDA 0.0 / MLA 0.014 → WBPU/MLA-4 |
| `CAND-FORM-81A71E63FC8E4921` | ambiguous_compound | **quarantined** | DMPA cross_pack_ambiguous retained |

FormulationFact count: 39 source + 10 slash-split = **49**.

## Normalization

| Metric | Value |
| --- | ---: |
| Normalization records | 64 |
| Identity (molar family / retained ±) | 64 |
| Converted | 0 |
| Not normalizable | 0 |

Raw source `raw_value` / `raw_unit` unchanged; normalized view written separately.

## DerivedFeature / not_computable

| Feature | Computed | Not computable |
| --- | ---: | ---: |
| `derived.process.tr1/tr2/tr3` | **15** (5 samples × 3) | 0 |
| `derived.nco_oh_ratio` | 0 | **5** (missing equivalent inputs) |
| `derived.hard_segment_fraction` | 0 | **5** (missing mass-basis inputs) |
| `derived.theoretical_solids` | 0 | **5** (missing mass solids/water) |
| **Total** | **15** | **15** |

Tr* used only the 10 validated Stage 3B ProcedureSteps.
The 3 unresolved Stage 3B procedure candidates did **not** participate.

## Formal normalized package

| Entity | Count |
| --- | ---: |
| Sample | 5 |
| FormulationFact | 49 |
| ProcedureStep | 10 |
| TestMethod | 10 |
| Measurement | 15 |
| DerivedFeature | 30 |

`validate_stage3c_artifact_set` → **valid**.

## Provider / resume

| Metric | First run | Explicit `--resume` |
| --- | ---: | ---: |
| provider_calls | 3 | 3 (persisted; no new execution) |
| real_provider_calls | 3 | 3 |
| cache_hits | 0 | 0 |
| input_tokens | 18670 | 18670 |
| output_tokens | 18561 | 18561 |
| fallback_calls | 0 | 0 |
| mock_calls | 0 | 0 |
| resumed | False | **True** |
| New billable calls on resume | — | **0** |

Routes:

1. `literature_slash_expression_classification:pro:enabled`
2. `literature_unit_basis_normalization:flash:disabled`
3. `literature_chemistry_derivation_audit:pro:enabled`

## Offline verification

```text
pytest -m "not deepseek_smoke"  → 392 passed
ruff check . / mypy backend scripts
python -m backend.cli llm route validate
python -m backend.cli artifacts validate
```

## Caveat (retained)

| Flag | Value |
| --- | --- |
| `journal_relation_path_validated` | true |
| `patent_inheritance_status` | **`patent_inheritance_real_pilot_pending`** |

Patent inheritance real-path remains pending; it did not block this journal Stage 3C.

## Out of scope (not started)

- Database persistence
- Review workbook
- Full 40-document corpus
- Re-running Stage 3B
