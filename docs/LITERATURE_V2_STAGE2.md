# Literature V2 Stage 2

Stage 2 performs DeepSeek-backed document profiling, semantic section mapping,
structure-aware chunking, and recall-oriented chunk classification for one
non-Gold document. It does not extract formulations, procedures, measurements,
or experiment entities.

## Responsibility boundary

- Python owns file preflight, parsing, hashes, stable IDs, natural chunk
  boundaries, table-cell provenance, schema validation, exact ID-set checks,
  cache/checkpoint keys, artifact writes, and safety gates.
- DeepSeek owns document-profile resolution, semantic section roles, table
  candidate/purpose semantics, and chunk relevance/category interpretation.
- `mock-local` is explicit deterministic test behavior. A failed real request is
  never replaced by mock output.

Preflight statuses are `valid`, `recoverable`, `corrupt_or_truncated`,
`encrypted`, and `unsupported`. Only the first two may reach a semantic route.
Sources are read-only and are never repaired or overwritten.

## Contracts and versions

- schema: `literature-stage2-v1.1`
- artifact: `corpus-v2-stage2-v1.1`
- profile prompt: `literature-document-profile-v1`
- section prompt: `literature-section-map-v1`
- classifier prompt: `literature-chunk-classification-v2`
- table-semantics prompt: `literature-table-semantics-v1`
- routing policy: `ds-routing-v1.3`

Each resolved `ProfileFieldResolution` contains a value and source
`evidence_ids`; unresolved fields contain `value=null`, `unresolved=true`, and
no evidence IDs. `ChunkClassificationBatch` rejects duplicate IDs, and the
pipeline rejects missing, extra, or cross-chunk evidence IDs.

The chunker defaults to 700 target tokens, 1200 maximum tokens, 120 overlap
tokens, 180 short-block merge tokens, and an 8000-token context-pack soft
target. Headings,
paragraphs, examples, captions, and complete tables are structural boundaries.
Relation statements are retained as one source unit. Table chunks carry cell
IDs, row/column indices, and ordered header paths.

Request soft targets are 12000 tokens for profile and section mapping, 8000 for
chunk classification, and 10000 for table semantics. They are not hard caps.
After routing, Python serializes the complete request (prompts, schema, payload,
headers, and repair instructions) and enforces:
`context_window - reserved_output - max(1024, 5% of context_window)`.
A missing model context window fails closed. Semantic units may exceed a soft
target with an explicit `semantic_unit_preserved` audit marker.

## Routes

- `literature_document_profile`: simple profile uses Flash without thinking;
  ambiguity escalates through `DeepSeekRouter`.
- `literature_section_map`: bounded mapping uses Flash; bilingual or structural
  ambiguity escalates.
- `literature_chunk_classification`: bounded 6–10 chunk intent uses Flash.
- `literature_chunk_classification_ambiguous`: Pro thinking/high route.

The existing routed executor supplies schema attachment, local JSON repair,
explicit repair routing, content-addressed cache, usage logging, retries, and
no-fallback behavior. Prompt, schema, routing policy, model, thinking mode, and
input content all participate in the cache key.

## Artifacts and resume

Final classification writes:

- `document_profile.json`
- `section_map.jsonl`
- `table_semantics.jsonl`
- `chunks.jsonl`
- `chunk_classification.jsonl`
- `candidate_context_packs.jsonl`
- `usage_report.json`
- `stage2_report.json`

Every artifact carries source/schema/field-dictionary/locator/artifact/routing
pins and sanitized per-call DeepSeek provenance (route, resolved model,
thinking configuration, hashes, usage, cache and billable flags), plus a prompt
version where semantic execution applies. `stage2_checkpoint.json` records a
source/prompt/routing fingerprint
and output hashes. A matching completed checkpoint resumes without provider
calls. Prompt or routing changes invalidate both checkpoint and routed cache.

## CLI and real pilot

Dry-run and mock:

```bash
python -m backend.cli literature corpus profile-one \
  --document-id LIT-XXXXXXXXXXXX --mode dry-run
python -m backend.cli literature corpus classify-one \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
python -m backend.cli literature corpus stage2-report \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
```

One-document real pilot:

```bash
AQUAPU_ALLOW_REAL_API=true python -m backend.cli literature corpus stage2-pilot-one \
  --manifest data/real_data/literature/01_manifest/corpus_manifest.csv \
  --document-id LIT-XXXXXXXXXXXX \
  --allow-real-api \
  --max-billable-calls 16 \
  --max-input-tokens 100000 \
  --max-output-tokens 40000 \
  --json-output
```

The selected document must be legally available and non-Gold. Output remains
under ignored local `data/real_data/`; execution stops after classification and
does not persist extracted experiments.

## Deferred

Stage 3 owns formulation, procedure, measurement, and observation extraction;
sample/relation resolution; chemistry calculations; database persistence; and
review workbooks. Full-corpus processing remains unavailable.
