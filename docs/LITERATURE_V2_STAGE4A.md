# Literature V2 Stage 4A — Human Review Workbook

Stage 4A exports a chemistry-researcher Excel workbook from Stage 3C
artifacts and imports reviewer decisions into a separate reviewed package.

**Hard stop:** no DeepSeek calls, no database writes, no Streamlit UI,
no full-corpus batch, no Stage 4B.

## Versions

| Item | Version |
| --- | --- |
| Stage 4A schema | `literature-stage4a-v1.0` |
| Stage 4A artifact | `corpus-v2-stage4a-v1.0` |
| Review workbook | `literature-review-workbook-v1` |
| Review decisions | `literature-review-decisions-v1` |
| Field dictionary | `pu-literature-fields-v1.0` |
| Locator | `evidence-locator-v1.0` |
| Artifact contract | `corpus-v2-artifact-v1.0` |
| Normalization | `literature-text-normalization-v1` |
| Calculation | `nco-oh-v1\|hard-segment-mass-fraction-v1\|theoretical-solids-v1\|process-tr-view-v1` |

## Flow

```text
Stage 3C artifacts
  → review_workbook.xlsx
  → reviewer decisions
  → review_decisions.jsonl + review_issues.jsonl
  → reviewed_document_package.json
```

Raw Stage 3C packages are never overwritten.

## Workbook sheets

1. `Review_Summary`
2. `Document`
3. `Samples`
4. `Formulation`
5. `Procedures`
6. `Test_Methods`
7. `Measurements`
8. `Derived_Features`
9. `Unresolved_Quarantined`
10. `Missing_Facts` (register source facts present but not extracted)
11. `Evidence_Index`
12. `Field_Dictionary`
13. `__Manifest` (hidden; importer-validated)

### Missing_Facts

Reviewers can register omitted source facts without changing existing
decision columns. Columns include `missing_fact_id`, `entity_type`,
`sample_id`, `test_method_id`, `canonical_field_code`, `raw_value`,
`raw_unit`, `evidence_ids`, locator fields, `reviewer_comment`, and
`disposition` (`report_missing` / `add_candidate` / `defer`).

Import writes `review_missing_facts.jsonl`. Only complete, evidence-valid
`add_candidate` rows for Sample / FormulationFact / ProcedureStep /
TestMethod / Measurement enter the reviewed package. DerivedFeature cannot
be added manually; dependents are recomputed. Incomplete Measurement
candidates become review issues only.

## CLI

```bash
python -m backend.cli literature review export \
  --scope corpus-v2 \
  --document-id LIT-1424950D5CED \
  --mode real

python -m backend.cli literature review validate \
  --scope corpus-v2 \
  --document-id LIT-1424950D5CED \
  --mode real

python -m backend.cli literature review import \
  --scope corpus-v2 \
  --document-id LIT-1424950D5CED \
  --mode real \
  --workbook data/real_data/literature/08_stage4a/documents/real/LIT-1424950D5CED/review_workbook.xlsx
```

Default `--scope pilot` keeps the existing v3.1.1 review path unchanged.

## Artifacts

`data/real_data/literature/08_stage4a/documents/{mode}/{document_id}/`

- `review_workbook.xlsx`
- `export_manifest.json`
- `stage4a_report.json`
- `workbook_validation.json` (after validate)
- `review_decisions.jsonl` / `review_issues.jsonl` / `reviewed_document_package.json` / `review_report.json` (after import)

## Decision rules

| Decision | Reviewed package |
| --- | --- |
| `accept` | included |
| `correct` | included after evidence/comment validation |
| `reject` | excluded; audited |
| `defer` / `pending` | excluded from approved facts |

DerivedFeatures with rejected/corrected inputs are recomputed or marked
`stale`; old computed values are never retained.

## Caveat

`patent_inheritance_real_pilot_pending` remains in the workbook summary and
Stage 4A report.
