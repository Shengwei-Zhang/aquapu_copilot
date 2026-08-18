# Literature V2 Stage 3B — Sample/Entity Relation Resolution

Stage 3B resolves Stage 3A candidates into a formal source-only
`DocumentPackage`: ExperimentSeries, Sample registry/aliases/relations,
cross-pack formulation disposition, procedure unmapped handling,
TestMethod identity merge, Measurement linking, and measurement value
evidence repair (`x ± y`, ranges, inequalities).

**Hard stop:** Stage 3B does **not** perform unit conversion, normalized
value computation, NCO/OH / hard-segment / Tr* derived features,
`DerivedFeature`, DB persistence, review workbooks, or multi-document runs.

## Inputs

| Source | Role |
| --- | --- |
| Stage 2 canonical artifacts | Evidence anchors, packs, tables/cells |
| Stage 3A candidates/issues/coverage | Validated / unmapped / quarantined candidates |
| Stage 3A.1 disposition matrix | Carry-over expectations |
| `pu-literature-fields-v1.0` | Field codes (unchanged) |
| Canonical evidence anchors | Quote/cell provenance |

Stage 2 classifier `sample_names` remain **hints only**, never identity.

## Pipeline order

1. Deterministic measurement `value_not_in_evidence` audit (before linking)
2. Sample registry from validated exact mentions (exact-code merge only)
3. Deterministic ExperimentSeries for composition families (e.g. WBPU/MLA-*)
4. DeepSeek sample relation / alias / series proposals (Flash)
5. DeepSeek cross-pack formulation resolution (Pro thinking/high)
6. Procedure unmapped disposition (Pro)
7. Relation completeness audit (Pro)
8. Build formal `DocumentPackage` + graph/package validation
9. Write Stage 3B artifacts + checkpoint

## Routing scenarios (`ds-routing-v1.3`)

| TaskType | Tier | Thinking |
| --- | --- | --- |
| `literature_sample_relation_resolution` | flash | disabled |
| `literature_cross_pack_fact_resolution` | pro | high |
| `literature_method_measurement_linkage` | pro | high |
| `literature_relation_completeness_audit` | pro | high |

All calls go through `RoutedExecutor → DeepSeekRouter → DeepSeekClient` and
are included in prompt/schema/routing/model/thinking cache keys.
Real mode forbids mock/fallback.

## Measurement evidence audit

Classifies `value_not_in_evidence` into deterministic causes:

1. exact value locator mismatch
2. Unicode/whitespace normalization mismatch
3. compound `x ± y`
4. range
5. inequality
6. footnote/superscript contamination
7. multiple values in one cell
8. aggregate statistic
9. model hallucination
10. wrong evidence anchor

For `x ± y`:

- keep original `raw_value_text` in formal `Measurement.raw_value`
- parse central value + uncertainty
- `uncertainty_type=unresolved` unless literature states SD/SE/CI
- never default `statistic` to SD
- cross-sample aggregates → AggregateStatistic path / quarantine, not Measurement

## Sample / relation rules

- Python owns stable `sample_id` / `series_id` / relation IDs
- Model proposes codes + existing evidence IDs only
- No fuzzy merge: WPU-1≠WPU-10, PU-A≠WPU-A, control≠blank, Base Example 1≠Example 1
- Graph validator rejects dangling IDs, self-loops, inheritance cycles,
  contradictory same-as, alias collisions, missing relation evidence
- Local explicit facts block inherited overrides
  (`local_explicit_blocks_inherited`)

## Cross-pack formulation gate

Promote only when sample is unique, field code validated, raw value/unit/basis
validated, evidence inside origin/supporting packs, and no contradictory
sample mapping. Slash compounds (e.g. `0.014/0`) stay quarantined.

## Artifacts

Under `data/real_data/literature/05_stage3b/documents/{mode}/{document_id}/`:

- `experiment_series.jsonl`
- `sample_registry.jsonl`
- `sample_relations.jsonl`
- `candidate_resolution.jsonl`
- `resolution_issues.jsonl`
- `measurement_value_audit.jsonl`
- `resolved_document_package.json`
- `usage_report.json`
- `stage3b_report.json`
- `stage3b_checkpoint.json`

Schema/artifact versions: `literature-stage3b-v1.0` /
`corpus-v2-stage3b-v1.0`.

## CLI

```bash
# mock-local
python -m backend.cli literature corpus stage3b-one \
  --document-id DOC --mode mock-local

# real pilot
AQUAPU_ALLOW_REAL_API=true python -m backend.cli literature corpus stage3b-pilot-one \
  --document-id LIT-1424950D5CED \
  --allow-real-api \
  --max-billable-calls 16 \
  --max-input-tokens 120000 \
  --max-output-tokens 50000 \
  --resume
```

## Out of scope (Stage 3C+)

- Unit normalization / derived features
- Review workbook
- Full 40-document corpus
- Patent inheritance real-path claim without a legal non-Gold Chinese patent
