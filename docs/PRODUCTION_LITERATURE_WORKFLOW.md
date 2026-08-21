# Production Literature Workflow

## Outcome

The application has one production entrypoint for native-text journal articles,
patents, master theses, and doctoral theses. It reuses the existing Literature
V2 stages and exposes them through FastAPI and Streamlit.

```text
Upload + rights confirmation
  -> content hash + isolated manifest
  -> native parse / OCR gate (zero provider calls)
  -> optional ChromaDB indexing
  -> Stage 2 structure and context packs
  -> Stage 3A evidence-bound candidates
  -> Stage 3B canonical relations/entities
  -> deterministic Stage 3C normalization/features
  -> Stage 4A review workbook
  -> Stage 4B delegated AI-final review or append-only human round-trip
  -> explicit reviewed release to SQLite + ChromaDB
  -> structured catalog + analytics + cited hybrid RAG
```

## Web use

Start the backend and frontend:

```bash
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py --server.port 8501
```

Open **Literature Extraction**. Registering a file only performs local parsing.
The source can also be indexed into `literature_chunks_real` for the existing
R&D Assistant.

For a local functional check, select `mock-local`. To call DeepSeek, select
`deepseek`, enter cumulative hard limits, and explicitly confirm the billed run.
The deployment must also set:

```bash
AQUAPU_ALLOW_REAL_API=true
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=...
```

The web confirmation does not bypass the server-side environment gate.

## API use

Register a source without any provider call:

```bash
curl -X POST http://localhost:8000/api/v1/literature/jobs \
  -F 'file=@paper.pdf' \
  -F 'title=Example paper' \
  -F 'document_type=journal_article' \
  -F 'language=en' \
  -F 'rights_confirmed=true' \
  -F 'index_for_rag=true'
```

Start a fail-closed DeepSeek run:

```bash
curl -X POST http://localhost:8000/api/v1/literature/jobs/JOB-.../start \
  -H 'content-type: application/json' \
  -d '{
    "mode": "deepseek",
    "target_stage": "stage4b_ai",
    "confirm_real_api": true,
    "confirm_ai_final_review": true,
    "ai_final_minimum_confidence": 0.8,
    "budget": {
      "max_billable_calls": 80,
      "max_input_tokens": 2000000,
      "max_output_tokens": 500000
    }
  }'
```

Monitor and search:

```bash
curl http://localhost:8000/api/v1/literature/jobs
curl http://localhost:8000/api/v1/literature/catalog
curl 'http://localhost:8000/api/v1/literature/facts?entity_type=measurements&query=peel'
curl http://localhost:8000/api/v1/literature/analytics
```

## AI-final or human review and release

For native-text sources, **AI/human review & release** supports a delegated
AI-final mode. It sends only the entity's bounded original quote, canonical
locator, bound EvidenceAnchor set, linked Sample/TestMethod, and allowed field
codes/units to DeepSeek. Python revalidates every suggestion. `accept`,
`correct`, and `reject` are applied only when the evidence gate passes and the
configured confidence threshold is met; everything else becomes unresolved.

This mode never writes `human_accepted`: artifacts record
`review_authority=ai_final_delegated`, `review_actor_type=llm`, raw provider
captures, exact usage, and `human_accepted=false`. A separate explicit release
transaction is still required before SQL/Chroma publication.

For a newly uploaded source, choosing `target_stage=stage4b_ai` performs
Stage 2 → Stage 3A → Stage 3B → deterministic Stage 3C → Stage 4A export →
evidence-bound AI final review in one recoverable job. The cumulative budget is
shared across every provider stage. Review batches write an atomic checkpoint,
reuse completed rows after interruption, and use a document-level `run.lock` to
prevent duplicate billing. Upstream unresolved/quarantined rows are explicitly
carried forward and are never silently promoted.

```bash
curl -X POST http://localhost:8000/api/v1/literature/jobs/JOB-.../review/ai-final \
  -H 'content-type: application/json' \
  -d '{
    "confirm_ai_final_review": true,
    "minimum_confidence": 0.8,
    "budget": {
      "max_billable_calls": 80,
      "max_input_tokens": 2000000,
      "max_output_tokens": 500000
    }
  }'
```

The human workbook path remains available when an independent human decision
record is required.

Download the Stage 4A workbook from the Jobs tab, fill only the unlocked human
columns, then use **Human review & release**. The preflight compares every cell
with the reference workbook and rejects changes to source fields, entity IDs,
Evidence_Index, formulas, manifests, or advisory LLM columns. Pending/defer rows
remain unresolved and are never promoted.

The API equivalents are:

```bash
curl -X POST http://localhost:8000/api/v1/literature/jobs/JOB-.../review/preflight \
  -F 'file=@filled_review.xlsx'

curl -X POST http://localhost:8000/api/v1/literature/jobs/JOB-.../review/import \
  -F 'file=@filled_review.xlsx'

curl -X POST http://localhost:8000/api/v1/literature/jobs/JOB-.../release \
  -H 'content-type: application/json' \
  -d '{"reviewer":"reviewer-id","confirm_release":true}'
```

Import writes a content-addressed Stage 4B revision plus decision,
reconciliation, coverage, derived-feature, validation, manifest, and resume
proof artifacts. Release is a separate explicit action: only the formal
reviewed package is persisted to versioned SQL tables and the
`literature_formal_entities` Chroma collection. A newer release supersedes the
previous searchable release without deleting its SQL lineage.

Search the released data with exact structured matching and vector ranking:

```bash
curl 'http://localhost:8000/api/v1/literature/search?query=peel&entity_type=measurement'
curl http://localhost:8000/api/v1/literature/releases
```

The existing R&D Assistant also searches reviewed formal-entity vectors for
`real` and `all` corpora. Citations prefer the bound source quote and page from
the released evidence record.

## Corpus expansion and batch isolation

Register native-text sources as jobs, then select the ready jobs in the
**Batches** tab. A batch freezes document order, target stage, per-document
budgets, and an aggregate budget before it can start. Documents execute with
one active document worker. Within that document, independent Stage 2 and
Stage 3A evidence packs use bounded provider concurrency. An ordinary parse,
extraction, or validation failure is recorded against that document and does
not discard successful sibling results.

Each batch writes `batch.json` plus `batch_quality_report.json` beneath
`data/real_data/literature/12_jobs/batches/`. The report separates valid,
review-required, and failed documents and records aggregate calls/tokens. A
DeepSeek batch is rejected unless every document has a budget and the sum of
those budgets fits the aggregate hard limit.

The deterministic next-corpus plan lives in
`data/real_data/literature/11_scale_readiness/production_expansion_r1/`. Planning
verifies source bytes, excludes Gold/OCR inputs and already completed IDs, and
makes zero provider calls. Its budget remains inactive until explicitly
approved.

## Safety and recovery

- The source hash determines the document ID; job IDs are unique.
- Upload manifests are isolated per job and existing corpus manifests are not
  overwritten.
- A process-wide execution lock prevents simultaneous document workers;
  independent evidence packs inside the active document use the configured
  bounded DeepSeek concurrency.
- Every completed stage is validated before the next stage begins.
- All real semantic stages share one `BudgetedRoutedProvider`; failed attempts
  cannot reset the document budget at a stage boundary.
- Raw provider final content is stored before schema/business validation.
- Existing content-addressed caches and stage checkpoints provide resume.
- OCR-required PDFs are marked `ocr_required` and cannot start.
- Formal pre-review catalog reads honor active Stage 3C pointers; released
  SQL/Chroma search exposes only explicitly released human-roundtrip or
  `ai_final_delegated` formal packages.
- Unresolved and quarantined records remain review items, not formal facts.
- Release is idempotent by document/package SHA and vector failures can be
  retried without duplicating SQL rows.

## Current boundary

The system is suitable for native-text extraction, delegated evidence-bound AI
review, optional human review, explicit reviewed database publication, and
evidence-grounded hybrid search. OCR, silent acceptance, release without an
explicit transaction, and autonomous industrial decisions remain outside this
workflow.
