# Literature V2 Stage 3A

Stage 3A performs evidence-bound PU fact **candidate** extraction from validated
Stage 2 artifacts. It outputs candidate envelopes, issues, coverage, and usage
reports. It does not resolve sample inheritance, derive chemistry features,
normalize units, write SQLModel/SQLite state, or produce review workbooks.

## Responsibility boundary

- DeepSeek owns chemical semantic understanding and candidate recognition across
  sample/formulation, procedure, test-method/measurement, and completeness audit
  prompts.
- Python owns stable IDs, evidence membership, field-code checks, numeric raw
  representation checks, table cell/header provenance, schema validation, cache
  keys, checkpoint hashes, dependency quarantine, duplicate/conflict detection,
  and coverage accounting.
- `mock-local` is explicit deterministic test behavior. Real mode never falls
  back to mock output.

Stage 3A consumes only validated Stage 2 artifacts:

- `document_profile.json`
- `section_map.jsonl`
- `chunks.jsonl`
- `chunk_classification.jsonl`
- `candidate_context_packs.jsonl`
- `table_semantics.jsonl` (data-table cell/header provenance)

Source facts are extracted from **primary** context packs only. Secondary packs
may support document-level cross-check signals but cannot be the sole evidence
for sample, formulation, procedure, or measurement facts, and cannot override a
primary source fact. `figure_axis`, reference, background-only, and invalid
tables do not enter fact extraction.

## Contracts and versions

- schema: `literature-stage3a-v1.1`
- artifact: `corpus-v2-stage3a-v1.2`
- field dictionary: `pu-literature-fields-v1.0` (unchanged)
- locator: `evidence-locator-v1.0`
- sample/formulation prompt: `literature-pu-sample-formulation-extraction-v2`
- procedure prompt: `literature-pu-procedure-extraction-v2`
- test/measurement prompt: `literature-pu-test-measurement-extraction-v2`
- completeness audit prompt: `literature-pu-extraction-completeness-audit-v3`
- routing policy: `ds-routing-v1.4`

Candidate envelopes are a Stage 3A-only contract. Formal `Sample`,
`FormulationFact`, `ProcedureStep`, `TestMethod`, and `Measurement` models are
not relaxed to accept incomplete candidates.

Each candidate carries:

- Python-generated `candidate_id`
- `candidate_type`
- `document_id`, `context_pack_id`, `extraction_batch_id`
- raw payload
- `evidence_ids`
- `source_scope`
- `validation_status`
- `issue_codes`
- provider provenance reference
- prompt/schema/routing versions

Supported `candidate_type` values:

- `sample_mention`
- `formulation_fact`
- `procedure_step`
- `test_method`
- `measurement`

DeepSeek may use response-local temporary references. Formal candidate IDs and
downstream entity IDs are generated only by Python.

## Sample identity

Stage 2 classifier `sample_names` are recall/prompt hints only and never create
a Sample candidate by themselves. A sample candidate must satisfy one of:

1. `exact_sample_code` — exact match in cited evidence quote or table cell
2. `table_header_sample` — name from data-table header/cell provenance
3. `implicit_executed_product` — anonymous stable ID when the paper describes an
   executed product without a sample code; marked review-required

Unanchored invented names are dropped; dependent facts are quarantined. A single
bad candidate does not hard-fail the document.

## Validation rules (summary)

- Evidence IDs must exist, belong to the document, and belong to the current pack
  or explicitly allowed adjacent/table context.
- Canonical field/property codes must exist in the field dictionary.
- Raw value/unit/text must locate in evidence; N/A/unknown/not reported are not
  fact values.
- Secondary-only measurements are rejected; derived features are forbidden.
- Table facts require data-table cell evidence plus row/column/header path.
- Numeric raw representation is preserved; normalization remains pending.
- Procedure sequence is assigned by Python from evidence order.
- Measurements without validated sample and method are quarantined.

Overlapping packs produce deterministic candidate IDs. Exact duplicates are
marked; conflicting source values generate conflict issues and are never
auto-overwritten by the latest model response.

Python first confirms primary-pack processing, candidate/evidence disposition,
data-table row consideration, sample/method linkage, and ID/payload integrity.
Only remaining semantic gaps enter completeness audit. Every request is a local
projection containing the current pack, intersecting/origin/supporting
candidates, necessary sample registry, current tables/issues, and direct
adjacent context. Unrelated candidates, global issues, secondary content, and
the repeated field dictionary are excluded. At most one bounded repair is
allowed per run; repair results re-enter the same evidence validation path.

## Routes

- Clear prose / simple formulation: Flash, thinking disabled
- Large structured sample/formulation extraction: Pro, thinking medium
  (JSON headroom; high reserved for inheritance / cross-pack / audit)
- Multi-header tables, cross-context methods, sample deixis, bilingual
  ambiguity (non-formulation): Pro, thinking high
- Clear local completeness gap: Flash, thinking disabled
- Multi-header/cross-pack completeness gap: Pro, thinking medium
- Explicit inheritance/relationship conflict: Pro, thinking high
- `output_exhausted` recovery: skip identical Pro/high → Pro/medium retry →
  one semantic pack split + deterministic merge (fail closed after caps)

All calls go through `RoutedExecutor → DeepSeekRouter → DeepSeekClient`. Prompt,
schema, routing, model, and thinking participate in the cache key. Schema repair
calls count toward the billable budget. Dynamic token hard limits remain in
force.

## Artifacts and resume

Stage 3A writes under `data/real_data/literature/04_stage3a/documents/`:

- `extraction_candidates.jsonl`
- `extraction_issues.jsonl`
- `extraction_coverage.json`
- `usage_report.json`
- `stage3a_report.json`
- `stage3a_checkpoint.json`
- `stage3a_batch_progress.json`
- `stage3a_completeness_audit_progress.json`
- `stage3a_checkpoint_revalidation.json`

Checkpoint fingerprints include Stage 2 input artifact hashes and output
SHA-256 digests. A matching completed checkpoint resumes with zero new billable
calls. Completed extraction batches persist full candidate/issue payloads,
record counts, payload hashes, and cache contracts via atomic replacement.
Recovered payloads are revalidated; same-ID/different-payload checkpoint data
fails closed. Completeness cache fingerprints are local, so unrelated candidate
changes do not invalidate every pack.

## CLI and real pilot

```bash
python -m backend.cli literature corpus stage3a-one \
  --document-id LIT-XXXXXXXXXXXX --mode dry-run
python -m backend.cli literature corpus stage3a-one \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
python -m backend.cli literature corpus stage3a-report \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
```

One-document real pilot:

```bash
AQUAPU_ALLOW_REAL_API=true python -m backend.cli literature corpus stage3a-pilot-one \
  --document-id LIT-1424950D5CED \
  --allow-real-api \
  --max-billable-calls 20 \
  --max-input-tokens 160000 \
  --max-output-tokens 60000 \
  --json-output
```

After the first success, an explicit `--resume` re-run must add zero billable
calls.

## Deferred to Stage 3B+

- sample relation / inheritance final resolution
- derived features and chemical calculations
- unit auto-conversion
- SQLModel / SQLite persistence
- review workbook
- multi-document batching
- embedding or ML pipelines
