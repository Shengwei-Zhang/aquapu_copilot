# Literature V2 Stage 3A.1 Report — Semantic Convergence

Pilot document: `LIT-1424950D5CED`
Status: **Stage 3A.1 complete — Stage 3B recommended with conditions**
Stage 3B was **not** started.

## Versions

| Item | Version |
| --- | --- |
| Stage 3A schema | `literature-stage3a-v1.1` |
| Stage 3A artifact | `corpus-v2-stage3a-v1.1` |
| Field dictionary | `pu-literature-fields-v1.0` (**unchanged**) |
| Locator | `evidence-locator-v1.0` |
| Routing policy | `ds-routing-v1.3` |
| Sample/formulation prompt | `literature-pu-sample-formulation-extraction-v2` |
| Procedure prompt | `literature-pu-procedure-extraction-v2` |
| Test/measurement prompt | `literature-pu-test-measurement-extraction-v2` |
| Completeness audit prompt | `literature-pu-extraction-completeness-audit-v2` |

## What changed in 3A.1

1. Disposition audit of the original 45 dropped candidates → matrix in
   [`LITERATURE_V2_STAGE3A1_DISPOSITION_MATRIX.md`](LITERATURE_V2_STAGE3A1_DISPOSITION_MATRIX.md)
2. Candidate status distinguishes `validated` / `unmapped` / `quarantined` /
   `dropped` / `conflict` (plus `duplicate`)
3. Dynamic allowed-field catalog from `pu-literature-fields-v1.0`; model must
   pick exact codes or return `canonical_field_code=null` + `unmapped_*`
4. Pseudo codes `mole_ratio` / `mole_percent` / `monomer_loading` treated as
   value-basis/unit semantics and mapped only via material + header context
5. Python-owned unique `origin_context_pack_id` within extraction batch;
   cross-pack → `quarantined` + `cross_pack_resolution_required`
6. Completeness audit receives disposition summary; already-dispositioned
   evidence (including unmapped) is not repaired again
7. Table label resolution hardened (`Table N` / `TBL-N` → Stage 2 IDs); cell
   recovery from chunk citations when value cells exist

## Formulation status: before → after

| Metric | Stage 3A | Stage 3A.1 |
| --- | ---: | ---: |
| formulation candidates | 64 | 58 |
| validated | 25 | **52** |
| dropped | 39 | **0** |
| quarantined | 0 | **6** (cross-pack) |
| unmapped | n/a | 0 |

All 58 formulation candidates are now classifiable as validated / quarantined
(invalid cross-pack) — none silently lost as unknown-field drops.

## Aggregate candidate status (3A.1 pilot)

| Type | Total | Validated | Unmapped | Dropped | Quarantined |
| --- | ---: | ---: | ---: | ---: | ---: |
| sample_mention | 11 | 6 | 0 | 5 | 0 |
| formulation_fact | 58 | 52 | 0 | 0 | 6 |
| procedure_step | 17 | 10 | 3 | 4 | 0 |
| test_method | 11 | 11 | 0 | 0 | 0 |
| measurement | 30 | 15 | 0 | 15 | 0 |
| **Total** | **127** | **94** | **3** | **24** | **6** |

Disposition counts: `mapped_existing_field=94`,
`hallucinated_or_evidence_invalid=24`, `evidence_valid_but_unresolved=3`.

## Original 45 dropped — disposition summary

| Bucket | Count | Final handling |
| --- | ---: | --- |
| `mole_ratio` + material (PTMG/H12MDI/DMPA/TEA/EDA/MLA) | 30 | Mapped to existing formulation fields + `value_basis=molar` / unit retained |
| `mole_percent` / `monomer_loading` + MLA | 9 | Mapped to `formulation.chain_extender` when MLA role clear |
| Procedure `value_not_in_evidence` | 5 | Remain `dropped` / hallucinated_or_evidence_invalid |
| `cure_temperature` | 1 | Alias → `process.curing_drying` when evidence supports |

No blind global aliases were introduced.

## mole_ratio / mole_percent / monomer_loading — final handling

- **Not** dictionary field codes
- Expressible as `field + material_name_raw + value_basis/raw_unit`
- Re-pilot model mostly emitted exact dictionary codes; Python still coerces
  pseudo codes when they appear
- Validated formulation units observed: `mole ratio`, `mol`, `mol %` with
  `value_basis=molar`

## Field dictionary v1.1?

**No.** Keep `pu-literature-fields-v1.0`.

The three unmapped procedure concepts are free-text action descriptions, not
stable recurring domain field gaps:

- Mixing of lignin, BAPA, water, and formaldehyde
- Precipitation, filtration, washing, and drying of lignin amine
- Reaction termination and FTIR confirmation

No v1.1 proposal is filed; Stage 3B may later map these to existing
`process.*` codes if evidence warrants.

## Origin / supporting pack attribution

- Every validated candidate has exactly one `origin_context_pack_id`
- Origin is always a pack from the candidate’s `extraction_batch_id`
- 6 candidates quarantined with `cross_pack_resolution_required` (no forged origin)
- Supporting packs recorded when multiple batch packs contain cited evidence
- Model pack IDs are not trusted

## Provider / token / cache / resume

Successful extracted run:

| Metric | Value |
| --- | --- |
| provider | DeepSeek |
| real_provider_calls | 3 |
| cache_hits | 6 |
| mock_calls | 0 |
| fallback_calls | 0 |
| input_tokens | 56141 |
| output_tokens | 13051 |
| completeness_repair_count | 1 |

Explicit `--resume` after checkpoint:

- `resumed=true`
- usage counters unchanged (no new billable execution)
- artifact validation passed
- mock=0, fallback=0

## Offline verification

- `pytest -m "not deepseek_smoke"` — passed
- `ruff check .` — passed
- `mypy backend scripts` — passed
- `python -m backend.cli llm route validate` — passed
- `python -m backend.cli artifacts validate` — passed

## Stage 3B gate checklist

| Criterion | Result |
| --- | --- |
| 1. Original 45 dropped have explicit disposition | Pass (matrix) |
| 2. Evidence-valid field gaps not lost as dropped | Pass (`unmapped` retained) |
| 3. Formulation candidates classifiable | Pass (52 validated / 6 quarantined) |
| 4. Validated candidates unique origin pack | Pass |
| 5. Cross-pack quarantined, not forced | Pass (6) |
| 6. No out-of-list canonical field codes on validated | Pass |
| 7. Genuine dictionary gap → v1.1 proposal + stop | N/A (no gap) |
| 8. Offline + resume verification | Pass |

## Recommendation

**Recommend entering Stage 3B** for relation resolution / normalization on this
pilot document, with these carry-overs:

- Resolve the 6 cross-pack quarantined formulation facts in 3B (do not forge
  origin in 3A)
- 15 measurements remain dropped for `value_not_in_evidence` (often `±`
  aggregate strings) — 3B should not invent values
- 3 unmapped procedure concepts stay outside formal ProcedureStep until a
  safe process code is chosen

**Stop here.** Do not start Stage 3B in this change set.
