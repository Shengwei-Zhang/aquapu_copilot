# Literature V2 Stage 4A.2 Report — Post-Review Reconciliation

Pilot document: `LIT-1424950D5CED`
Status: **Stage 4A.2 reconciled — stop before Stage 4B**
No OCR. No database. No full-corpus batch. No new documents.

## Immutable inputs (unchanged)

| Artifact | Status |
| --- | --- |
| Stage 3C `normalized_document_package.json` | unchanged (`49376c04…20206`) |
| `review_workbook.xlsx` / `review_workbook_filled.xlsx` | not modified |
| First-import `review_decisions.jsonl` | unchanged |
| First-import `review_missing_facts.jsonl` | unchanged |
| First-import `reviewed_document_package.json` | unchanged |

## Outputs

Root: `data/real_data/literature/09_stage4a2/documents/real/LIT-1424950D5CED/`

| File | Role |
| --- | --- |
| `candidate_duplicate_audit.json` | Stage 3A duplicate audit (15 groups) |
| `candidate_id_migration.jsonl` | 15 old→new candidate ID migrations |
| `lineage/stage3a_pre_repair/` | Immutable archive of Stage 3A v1.1 |
| `review_rebase_report.json` | Proves no silent entity/evidence drift |
| `measurement_linkage_audit.jsonl` | 15/15 measurements linked |
| `test_method_reconciliation.jsonl` | 11 Missing_Facts dispositions |
| `post_review_derived_features.jsonl` | Isolated stale + recomputed derived |
| `post_review_normalization.jsonl` | Recompute lineage |
| `reconciliation_issues.jsonl` | Non-blocking notes |
| `reviewed_reconciled_document_package.json` | Final reviewed-and-reconciled package |
| `stage4a2_report.json` | Gate summary |
| `lineage_manifest.json` | Fingerprints of immutable inputs |

## 1. Stage 3A `candidate_id` duplicate root cause

**Root cause:** canonical `extraction_candidates.jsonl` contained **15 groups** of same `candidate_id` with **different payloads** (overlapping batch extractions of dropped measurements). `_dedupe_and_conflict` uniquified dict keys but **did not rewrite `candidate_id`**.

**Not** cross-view-only duplicates. **Not** identical-row duplicates.

### Fix

1. Measurement ID generation now includes `local_ref`, `property_name_raw`, and `context_identity` (`context_pack_id|batch_id|local_ref`).
2. `_dedupe_and_conflict` always writes unique `candidate_id` back onto the candidate model.
3. Versioned repair: archive v1.1 → `lineage/stage3a_pre_repair/`; active Stage 3A bumped to **`corpus-v2-stage3a-v1.2`** with 15 migrations.
4. Stage 3C / Stage 4A first-import artifacts **not** regenerated; `review_rebase_report.json` confirms entity/evidence/review_row IDs unchanged.

## 2. Measurement linkage

| Metric | Value |
| --- | ---: |
| Measurements | 15 |
| linked | 15 |
| orphan | **0** |
| quarantined | 0 |

All 15 measurements reference accepted TestMethods (`TM-F719…`, `TM-9D6F…`, `TM-2689…`). Rejected duplicate TestMethods are not referenced.

## 3. Eleven test_method Missing_Facts

Clear deterministic patches — **provider_calls=0** (no DeepSeek).

| Disposition | Count | IDs |
| --- | ---: | --- |
| `patch_existing_method` (rate → identity impact) | 4 | MF-REV-006/008/010/012 |
| `method_attribute_only` (environment / geometry / coat weight) | 7 | MF-REV-007/009/011/013/014/015/016 |

No new TestMethods created. Patches applied onto the 4 accepted methods.

`MF-REV-005` remains `reported_missing_unanchored` / `eligible_for_reviewed_package=false` / `evidence_anchor_creation_required`.

## 4. DerivedFeature stale handling

| Metric | Value |
| --- | ---: |
| Stale isolated from first import | 13 |
| Recomputed (new IDs + lineage) | 30 |
| Stale in final package | **0** |

Old features retained in `post_review_derived_features.jsonl` with `isolation_status=isolated_stale`. Final package contains only registry recomputations from accept/correct/validated add_candidate inputs.

## 5. Final reconciled package counts

| Entity | Count |
| --- | ---: |
| samples | 5 |
| formulation_facts | 35 |
| procedure_steps | 12 |
| test_methods | 4 |
| measurements | 15 |
| derived_features | 30 (0 stale) |

## 6. Offline verification

| Check | Result |
| --- | --- |
| `pytest -m "not deepseek_smoke"` | **417 passed**, 1 deselected |
| `ruff check .` | passed |
| `mypy backend scripts` | passed (201 files) |
| `python -m backend.cli llm route validate` | OK |
| `python -m backend.cli artifacts validate` | **405/405 green** |
| `provider_calls` / `mock` / `fallback` | **0 / 0 / 0** |

## 7. Gate checklist (Stage 4B readiness)

| Gate | Met? |
| --- | --- |
| artifacts validate all green | yes |
| candidate duplicate root cause fixed | yes |
| review rebase no silent drift | yes |
| 15 measurements valid Sample/TestMethod links | yes |
| orphan measurement = 0 | yes |
| 11 test_method Missing_Facts disposed | yes |
| 13 stale DerivedFeature isolated/recomputed | yes |
| final package has no stale derived | yes |
| Stage 3C original hash unchanged | yes |
| mock=0, fallback=0, provider_calls=0 | yes |

**Stop:** Stage 4B is **not** entered in this step (`stage4b_recommended=false`).

## CLI

```bash
python -m backend.cli literature review reconcile \
  --scope corpus-v2 \
  --document-id LIT-1424950D5CED \
  --mode real
```

## Code touchpoints

| Area | Paths |
| --- | --- |
| Domain | `backend/domain/literature_stage4a2.py`; Stage 3A artifact version → v1.2 |
| Stage 3A ID / dedupe | `stage3a_validation.py`, `stage3a_pipeline.py` |
| Stage 4A.2 services | `stage4a2_{candidate_repair,reconcile,pipeline}.py` |
| CLI / config | `backend/cli.py` (`review reconcile`), `literature_v2_stage4a2_root` |
| Tests | `tests/unit/test_literature_v2_stage4a2.py` |
