# Literature V2 Stage 3B Report — Relation Resolution Pilot

Pilot document: `LIT-1424950D5CED`
Status: **Stage 3B complete — stop for Stage 3C approval**
Stage 3C (unit normalization / DerivedFeature) was **not** started.

## Versions

| Item | Version |
| --- | --- |
| Stage 3B schema | `literature-stage3b-v1.0` |
| Stage 3B artifact | `corpus-v2-stage3b-v1.0` |
| Field dictionary | `pu-literature-fields-v1.0` (**unchanged**) |
| Locator | `evidence-locator-v1.0` |
| Routing policy | `ds-routing-v1.3` |
| Sample relation prompt | `literature-pu-sample-relation-resolution-v1` |
| Cross-pack prompt | `literature-pu-cross-pack-fact-resolution-v1` |
| Method/measurement prompt | `literature-pu-method-measurement-linkage-v1` |
| Completeness prompt | `literature-pu-relation-completeness-audit-v1` |

## Sample / series

| Metric | Value |
| --- | ---: |
| Sample mentions before merge (validated Stage 3A) | 10 |
| Samples after exact-code merge | **5** |
| ExperimentSeries | **1** (`WBPU/MLA composition series`) |
| Relation edges | **0** (no evidence-validated alias/control/variant edges proposed) |
| Alias collisions / graph errors | **0** |

Canonical samples: `WBPU/MLA-0` … `WBPU/MLA-4` (exact merge of duplicate
validated mentions; WPU-1/WPU-10-style near-miss merge disabled).

Stage 2 `sample_names` were not used as identity.

## 6 cross-pack formulations — per-candidate disposition

| Candidate | Disposition |
| --- | --- |
| `CAND-FORM-F6FA8F621950D4D6` | `compound_slash_value_requires_split` (quarantined) |
| `CAND-FORM-0EBF01D955219B97` | `compound_slash_value_requires_split` (quarantined) |
| `CAND-FORM-735A84D34B958D74` | `compound_slash_value_requires_split` (quarantined) |
| `CAND-FORM-F95737A0768403B8` | `compound_slash_value_requires_split` (quarantined) |
| `CAND-FORM-6593F8D57DE97A98` | `compound_slash_value_requires_split` (quarantined) |
| `CAND-FORM-81A71E63FC8E4921` | `cross_pack_ambiguous` (quarantined) |

None forcibly attached to a nearest sample. All retained in
`candidate_resolution.jsonl` with provenance.

## 15 `value_not_in_evidence` measurements — root cause & disposition

All 15 audited as **`compound_expression_plus_minus`** →
**`promote_measurement`**.

| Candidate | raw_value_text | uncertainty | uncertainty_type |
| --- | --- | ---: | --- |
| `CAND-MEAS-D6B765C6DE76FB4F` | `32 ± 0.2` | 0.2 | unresolved |
| `CAND-MEAS-9421993ECD56FCBE` | `5 ± 0.3` | 0.3 | unresolved |
| `CAND-MEAS-A60F345D245D6F0B` | `950 ± 0.4` | 0.4 | unresolved |
| `CAND-MEAS-18F4981CF9ABA401` | `34 ± 0.3` | 0.3 | unresolved |
| `CAND-MEAS-CBCA9430C7C6E9AD` | `6 ± 0.2` | 0.2 | unresolved |
| `CAND-MEAS-39D424D10E84E370` | `930 ± 0.3` | 0.3 | unresolved |
| `CAND-MEAS-CFD33902FF39A56A` | `36 ± 0.2` | 0.2 | unresolved |
| `CAND-MEAS-4F7206645003448E` | `8 ± 0.1` | 0.1 | unresolved |
| `CAND-MEAS-EC9730738C3C85B6` | `901 ± 0.4` | 0.4 | unresolved |
| `CAND-MEAS-94800A8038C2F727` | `39 ± 0.2` | 0.2 | unresolved |
| `CAND-MEAS-5ED3BB1B51A4E43F` | `11 ± 0.1` | 0.1 | unresolved |
| `CAND-MEAS-24F0F1E9CEE65759` | `840 ± 0.6` | 0.6 | unresolved |
| `CAND-MEAS-6A59E7417730452D` | `44 ± 0.1` | 0.1 | unresolved |
| `CAND-MEAS-3981B5EB93CBF97C` | `17 ± 0.1` | 0.1 | unresolved |
| `CAND-MEAS-D3233BF2F71D9FBD` | `804 ± 0.9` | 0.9 | unresolved |

Formal package retains original `raw_value` strings with `±`;
`Measurement.statistic` remains `null` (no SD assumption).

## 3 procedure unmapped — per-candidate disposition

| Candidate | Model disposition | Python status | Notes |
| --- | --- | --- | --- |
| `CAND-PROC-752CD69FF0923575` | `map_existing_process_field` | **unresolved** (`procedure_unmapped_retained`) | No `canonical_field_code` returned; mixing lignin/BAPA/formaldehyde kept with provenance |
| `CAND-PROC-C91308415C3EEE7A` | `map_existing_process_field` | **unresolved** (`procedure_unmapped_retained`) | Precipitation/filtration/washing/drying; no safe field code |
| `CAND-PROC-787A5A0843D45AF0` | `map_existing_process_field` | **unresolved** (`procedure_unmapped_retained`) | Reaction termination + FTIR; not rewritten into synthetic steps |

None silently dropped.

## Formal DocumentPackage counts

| Entity | Count |
| --- | ---: |
| Sample | 5 |
| ExperimentSeries | 1 |
| FormulationFact | 39 |
| ProcedureStep | 10 |
| TestMethod | 10 |
| Measurement | 30 |
| AggregateStatistic | 0 |
| Orphan Measurement | **0** |

Audit counters: `unresolved=3`, `quarantined=6`, `conflict=0`.

(39 formulation facts = Stage 3A validated facts with resolvable sample links;
6 cross-pack remain quarantined outside the formal package.)

## Relation graph validation

- No dangling sample/method IDs in formal package
- No self-loops / inheritance cycles
- No alias collisions
- `validate_stage3b_artifact_set` → **valid**
- Canonical serialize → deserialize → serialize stable

## Provider / cache / resume

| Metric | First resolved run | Explicit `--resume` |
| --- | ---: | ---: |
| `provider_calls` | 4 | 4 (persisted; no new execution) |
| `real_provider_calls` | 4 | 4 |
| `cache_hits` | 4 | 4 |
| `input_tokens` | 5956 | 5956 |
| `output_tokens` | 5899 | 5899 |
| `fallback_calls` | 0 | 0 |
| `mock_calls` | 0 | 0 |
| `resumed` | False | **True** |
| New billable calls on resume | — | **0** |

Routes used:

1. `literature_sample_relation_resolution:flash:disabled`
2. `literature_cross_pack_fact_resolution:pro:enabled`
3. `literature_relation_completeness_audit:pro:enabled` (procedure disposition)
4. `literature_relation_completeness_audit:pro:enabled` (completeness audit)

## Offline verification

```text
pytest -m "not deepseek_smoke"   → 380 passed
ruff check .                     → All checks passed
mypy backend scripts             → Success
python -m backend.cli llm route validate
python -m backend.cli artifacts validate
```

Unit coverage: `tests/unit/test_literature_v2_stage3b.py` (alias merge,
similar-but-distinct, ±/range/inequality, dry/wet methods, cross-pack
quarantine, procedure retain, package round-trip, resume provider=0,
real-mode safety).

## Patent / journal caveat

| Flag | Value |
| --- | --- |
| `journal_relation_path_validated` | **true** |
| `patent_inheritance_status` | **`patent_inheritance_real_pilot_pending`** |

No legal non-Gold Chinese patent was available for a real inheritance path.
This report does **not** claim patent inheritance has been validated on a
real patent document. Synthetic fixture coverage exists for
「其余同实施例1」 relation handling in unit tests.

## Manual spot-check checklist (completed)

- [x] All ExperimentSeries
- [x] All Sample + aliases
- [x] All relation edges (none emitted)
- [x] 6 cross-pack formulations
- [x] 15 value_not_in_evidence measurements
- [x] 3 unmapped procedures
- [x] TestMethod identity (dry/wet kept distinct via identity key)
- [x] unresolved / quarantined / conflict

## Stage 3C gate

Stage 3B is ready for review. **Do not start Stage 3C** until approved.
Forbidden next steps without approval: unit conversion, normalized value
auto-calculation, DerivedFeature, DB migration, review workbook, 40-doc run.
