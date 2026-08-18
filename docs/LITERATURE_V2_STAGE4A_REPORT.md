# Literature V2 Stage 4A Report — Review Workbook Pilot

Pilot document: `LIT-1424950D5CED`
Status: **Stage 4A complete — stop before Stage 4B**
Stage 0–3C were **not** re-executed. No DeepSeek calls. No auto-accept import.

## Modified / added files

| Area | Paths |
| --- | --- |
| Domain | `backend/domain/literature_stage4a.py`; `CalculationStatus.STALE` in `unified_extraction_schemas.py` |
| Services | `backend/services/literature/stage4a_{safety,rows,workbook,import,pipeline}.py` |
| Config / CLI | `backend/core/config.py`, `config/literature_extraction_v2.yaml`, `backend/cli.py` |
| Manifest | `backend/services/artifact_manifest.py` (`validate_stage4a_artifact_set`) |
| Tests | `tests/unit/test_literature_v2_stage4a.py` |
| Docs | `docs/LITERATURE_V2_STAGE4A.md`, `docs/LITERATURE_V2_STAGE4A_REPORT.md` |

## Workbook location

`data/real_data/literature/08_stage4a/documents/real/LIT-1424950D5CED/review_workbook.xlsx`

## Sheet row counts

| Sheet | Rows |
| --- | ---: |
| Review_Summary | 13 |
| Document | 1 |
| Samples | 5 |
| Formulation | 49 |
| Procedures | 10 |
| Test_Methods | 10 |
| Measurements | 15 |
| Derived_Features | 30 |
| Unresolved_Quarantined | 4 |
| Missing_Facts | 20 (empty registration template) |
| Evidence_Index | 88 |
| Field_Dictionary | 96 |
| __Manifest | 22 (hidden) |

## Missing_Facts support

**Supported.** Sheet `Missing_Facts` registers source facts present in the
document but not extracted by Stage 0–3C.

| Item | Behavior |
| --- | --- |
| Fields | `missing_fact_id`, `entity_type`, `sample_id`, `test_method_id`, `canonical_field_code`, `raw_value`, `raw_unit`, `evidence_ids`, page/table/cell/header/`source_quote`, `reviewer_comment`, `disposition` |
| Disposition | `report_missing` / `add_candidate` / `defer` |
| Import artifact | `review_missing_facts.jsonl` |
| Package entry | only complete, evidence-valid `add_candidate` source facts |
| Forbidden | manual DerivedFeature creation |
| Incomplete Measurement | recorded as review issue only |

Workbook features: frozen header row, auto-filter, wrapped text, decision dropdown
(`pending/accept/correct/reject/defer`), status colors (non-semantic-only), no macros,
no embedded PDF, relative source locator only (`LIT-1424950D5CED.pdf`).

## Stage 3C quantity reconciliation

| Metric | Stage 3C | Workbook |
| --- | ---: | ---: |
| samples | 5 | 5 |
| formulation facts | 49 | 49 |
| procedure steps | 10 | 10 |
| test methods | 10 | 10 |
| measurements | 15 | 15 |
| derived features | 30 | 30 |
| computed derived | 15 | 15 |
| not computable | 15 | 15 |
| unresolved procedure | 3 | 3 |
| quarantined formulation | 1 | 1 |

Counts are dynamically aggregated from Stage 3C / Stage 3B sidecar artifacts.

## Evidence coverage

- Evidence anchors indexed: **88**
- Entity-row evidence IDs unresolved against Evidence_Index: **0**

## Manifest / fingerprint

| Field | Value |
| --- | --- |
| source_hash | `1424950d5ced…fc37` |
| workbook_content_fingerprint | `ada53c9c60964512319a86dff09098dd60390f54077944dc8fe95e67e44df6b3` |
| immutable_row_fingerprint | `522fc86aea09a3d4f03012a8b10f66370970ac6187d9fc6cc4a0c1770918a262` |
| review_export_version | `literature-review-workbook-v1` |
| review_decisions_version | `literature-review-decisions-v1` |
| field / locator / contract | `pu-literature-fields-v1.0` / `evidence-locator-v1.0` / `corpus-v2-artifact-v1.0` |
| normalization / calculation | `literature-text-normalization-v1` / formula-version bundle |
| provider_calls | **0** |

## Synthetic decision round-trip

Covered in `tests/unit/test_literature_v2_stage4a.py`:

- accept / correct / reject / defer
- correct missing replacement evidence → rejected
- reject missing reason → rejected
- unknown corrected field code → rejected
- formula injection escape on export; formula in reviewer cells rejected on import
- stale workbook source_hash mismatch rejected
- duplicate `review_row_id` rejected
- DerivedFeature dependency stale/recompute after input correct
- Stage 3C package hash unchanged across import
- repeated import deterministic
- real export+validate `provider_calls=0`

No reviewer decisions were auto-filled into the real workbook.

## Stale / tamper detection

Importer rejects:

- source / Stage 3C artifact hash mismatch
- version mismatch
- unknown / duplicate / missing `review_row_id`
- unknown entity IDs
- immutable column edits
- illegal decisions
- missing correct/reject rationale
- missing replacement evidence for value edits
- unknown replacement evidence IDs
- Excel formulas in reviewer input cells

## DerivedFeature stale propagation

If any input formulation fact / procedure step is `reject` or `correct`, dependent
DerivedFeatures are invalidated. Import either recomputes from approved inputs or
marks `calculation_status=stale` with `missing_reason=ambiguous`. Old computed
values are never retained.

## Provider call count

| Path | provider_calls |
| --- | ---: |
| export | 0 |
| validate | 0 |
| unit/integration Stage 4A tests | 0 |
| default Stage 4A pipeline | 0 |

## Full verification

```text
pytest -m "not deepseek_smoke"  → 402 passed, 1 deselected
ruff check .                    → All checks passed
mypy backend scripts            → Success
python -m backend.cli llm route validate → OK
python -m backend.cli artifacts validate → OK
literature review validate --scope corpus-v2 → valid=true
```

## Caveat

`patent_inheritance_status=patent_inheritance_real_pilot_pending` is retained in
Review_Summary, workbook manifest, and Stage 4A report.

## Stage 4B recommendation

**Not yet.** Stage 4A journal workbook export/validate path is ready for human
review of `LIT-1424950D5CED`. Enter Stage 4B heterogeneous-document pilot only
after chemists complete at least one real decision round-trip on this workbook
and patent inheritance remains explicitly caveat'd.
