# Literature V2 Stage 3C — Normalization and DerivedFeature

Stage 3C consumes Stage 3B `resolved_document_package` and produces a
**normalized view** plus deterministic `DerivedFeature` records with full
lineage. Raw source facts are never mutated in place.

**Hard stop:** no database writes, no review workbook, no full 40-document run.

## Inputs

- Stage 3B artifacts (not re-run)
- Stage 3A candidates for slash quarantined rows
- `pu-literature-fields-v1.0` (unchanged)

## Pipeline

1. Measurement ± uncertainty audit/dedupe (collapse scalar + `x ± y` pairs)
2. Slash expression semantic classification and optional split
3. Unit/basis normalization proposals (DeepSeek) + Decimal apply (Python)
4. DerivedFeature: NCO/OH, hard-segment, theoretical solids, Tr1/Tr2/Tr3
5. Write normalized package + audit artifacts + checkpoint

## Routing (`ds-routing-v1.3`)

| TaskType | Tier |
| --- | --- |
| `literature_unit_basis_normalization` | flash |
| `literature_slash_expression_classification` | pro/high |
| `literature_chemistry_derivation_audit` | pro/high |

## Artifacts

`data/real_data/literature/07_stage3c/documents/{mode}/{document_id}/`

- `measurement_uncertainty_audit.jsonl`
- `slash_expression_disposition.jsonl`
- `normalization_records.jsonl`
- `derived_features.jsonl`
- `normalization_issues.jsonl`
- `normalized_document_package.json`
- `usage_report.json`
- `stage3c_report.json`
- `stage3c_checkpoint.json`

Versions: `literature-stage3c-v1.0` / `corpus-v2-stage3c-v1.0`.

## CLI

```bash
AQUAPU_ALLOW_REAL_API=true python -m backend.cli literature corpus stage3c-pilot-one \
  --document-id LIT-1424950D5CED \
  --allow-real-api \
  --max-billable-calls 12 \
  --max-input-tokens 100000 \
  --max-output-tokens 40000 \
  --resume
```

## Caveat

`patent_inheritance_real_pilot_pending` is retained; journal Stage 3C is not blocked.
