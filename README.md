# AquaPU R&D Copilot

**Evidence-grounded AI platform for waterborne polyurethane adhesive R&D.**

- Local product runtime: **reviewed releases searchable**
- Gold validation: **179/179**
- Validation snapshot: **775 passed, 1 optional provider smoke test skipped**
- Routing policy: **ds-routing-v1.4**
- Pilot machine ready: **true**
- Reviewed formal releases: **25**
- Formal entities / full-text chunks: **469 / 590**

AquaPU R&D Copilot is a portfolio-grade research-support application for
turning formulation records and technical literature into traceable,
reviewable R&D knowledge. It combines deterministic validation, evidence-bound
LLM extraction, retrieval-augmented generation, exploratory analytics,
baseline modeling, and constrained next-experiment recommendations.

The local private runtime has completed SQL/Chroma publication and retrieval
acceptance. It is not a public or enterprise production deployment and is not
approved for industrial, safety, regulatory, or autonomous formulation decisions.

## Overview

The application provides six connected workflows:

1. Import and validate formulation and experiment records.
2. Extract structured experiments from PDF/DOCX literature.
3. Ask evidence-grounded questions across records and documents.
4. Explore formulation-process-property relationships.
5. Generate bounded experiment candidates with uncertainty and OOD warnings.
6. Upload journal articles, patents, and theses into a resumable Literature V2
   job, then browse formal source-derived entities and unresolved review items.

The public repository is source-only. It includes synthetic demo data, compact
Gold assertions, schemas, prompts, and tests. Original papers, local review
workbooks, model files, databases, caches, and API responses are excluded.

## Problem

Polymer R&D knowledge is commonly fragmented across spreadsheets, reports,
papers, instrument exports, and handwritten summaries. This makes it difficult
to:

- normalize material names, units, and test conditions;
- link formulations, process steps, samples, and measurements;
- distinguish source evidence from model interpretation;
- reuse historical experiments safely;
- compare candidates without leaking post-characterization information; and
- preserve a human approval boundary before data enters formal analysis.

AquaPU R&D Copilot addresses these problems with explicit schemas, provenance,
deterministic checks, bounded model contexts, and review gates.

## Key Features

- CSV/XLSX formulation ingestion with mapping, unit normalization, mass-balance
  warnings, duplicate checks, and explicit confirmation.
- Text-based PDF/DOCX parsing and experimental-section detection.
- Table, formulation, sample, procedure, test-method, figure, and measurement
  extraction.
- Unified hierarchy:
  `Document → ExperimentSeries → Sample → Measurement`.
- Cell/page-level evidence, source quotes, record lineage, and foreign keys.
- Python validation for numeric tables, units, completeness, and evidence
  consistency.
- Scenario-based DeepSeek routing across deterministic processing, Flash,
  Pro high, and Pro max.
- Modular machine audit with separate provider, schema, evidence, Gold, and
  audit statuses.
- Human Review Gate with review workbooks, append-only logs, approval rules,
  and non-overwriting apply.
- FastAPI backend and Streamlit frontend.
- SQLite and ChromaDB for local structured and vector persistence.
- Routed RAG with citation whitelisting and insufficient-evidence handling.
- EDA, similarity search, baseline property modeling, model cards, constrained
  recommendation, uncertainty, and OOD signals.

## System Architecture

```text
Browser
  |
  v
Streamlit frontend
  |
  | REST /api/v1
  v
FastAPI backend
  |-- ingestion and experiment services
  |-- literature extraction and review services
  |-- routed RAG and citation validation
  |-- EDA, modeling, recommendation, reporting
  |
  |-- SQLite / SQLModel        structured records
  |-- ChromaDB                 document vectors
  |-- local artifact storage   uploads, models, reports
  `-- DeepSeek API             explicitly enabled routed tasks
```

Pydantic models define transport and domain contracts. Repositories isolate
persistence, services own business rules, and API routers remain thin.
`Settings` and `PathResolver` resolve project paths and environment overrides.

See [Architecture](docs/ARCHITECTURE.md). Product screenshots are intentionally
not fabricated; planned image slots are documented in
[docs/images/README.md](docs/images/README.md).

## Literature Extraction Workflow

```text
Legal local PDF/DOCX
  → local parsing and section detection
  → table/figure/text preprocessing
  → bounded semantic extraction
  → Pydantic normalization
  → deterministic validation
  → modular machine audit
  → delegated AI-final review or human review workbook
  → evidence-validated formal copy only
```

The unified literature schema captures:

- documents and sections;
- experiment series and samples;
- materials and formulation components;
- procedures, branches, and steps;
- test methods and standards;
- numeric and categorical measurements;
- figures, observations, table cells, and provenance.

The pipeline does not send whole PDFs to DeepSeek and does not treat model
output as approved experimental data.

For native-text sources, the production UI can target `stage4b_ai` to run the
entire extraction and delegated evidence-bound AI review as one checkpointed,
cumulative-budget job. Scans remain excluded, human columns remain untouched,
and unproven rows remain in the unresolved/quarantine sidecar.

### Production literature workspace

The Streamlit **Literature Extraction** page is the unified production entrypoint.
It replaces document-specific operational scripts for new uploads:

1. upload PDF, DOCX, TXT, or Markdown and confirm source rights;
2. run a zero-provider native-text/OCR preflight;
3. optionally index the source in ChromaDB for evidence-grounded RAG;
4. start a mock-local run, or explicitly confirm a budgeted DeepSeek run;
5. monitor Stage 2, 3A, 3B, 3C, and 4A checkpoints;
6. search formal Samples, FormulationFacts, Procedures, TestMethods,
   Measurements, and computed DerivedFeatures from active reviewed releases;
7. delegate final evidence review to AI (native text only), or download the
   generated workbook for an optional human round-trip;
8. keep ambiguous, invalid, or low-confidence rows unresolved instead of
   promoting them;
9. explicitly publish the reviewed formal subset to SQLite and ChromaDB;
10. search released entities with structured filters, vector ranking, and evidence quotes.

The UI defaults to the reviewed SQL/Chroma release plane. Active Stage 3C
packages remain available as a clearly labelled audit view and must not be
interpreted as formal data.

Real execution is fail-closed unless `AQUAPU_ALLOW_REAL_API=true`, a DeepSeek
key, and a cumulative calls/input/output budget are all supplied. The same
budget object is shared across semantic stages. Provider final content is
atomically captured before validation. OCR-required documents remain excluded
from the current native-text capability rather than silently degraded.

See [Production Literature Workflow](docs/PRODUCTION_LITERATURE_WORKFLOW.md).

### Literature V2 parse foundation

Phase 0 and Phase 1A add a provider-neutral, local-only parse foundation for
mixed Chinese/English papers, patents, theses, supporting information, and
reports. The foundation defines a content-addressed corpus manifest,
`SourceDocument`/`SourcePage`/`SourceBlock` contracts, PDF/DOCX/TXT/Markdown
adapters, deterministic page-quality checks, and an explicitly unavailable OCR
adapter. It does not classify or extract experiments, call an LLM, write the
experiment database, or alter human-review state.

The two frozen Gold Pilot document IDs remain excluded. V2 formal parse
artifacts use `data/real_data/literature/02_parsed/documents/{document_id}/`;
dry-run reports are isolated under
`data/real_data/literature/06_reports/dry_run/`. The maintained corpus manifest
is never overwritten: inventory writes `proposed_manifest.csv` and a diff
report.

## DeepSeek Routing

All routed tasks use the policy-backed `DeepSeekRouter` and
`config/deepseek_routing.yaml`:

- **Deterministic Python**: IDs, joins, unit conversion, table completeness,
  schema checks, and other unambiguous operations.
- **DeepSeek Flash / non-thinking**: bounded classification and simple
  structured extraction.
- **DeepSeek Flash / thinking**: bounded tasks that need limited reasoning.
- **DeepSeek Pro / high**: cross-table experiment definition and default
  procedure-branch reconstruction.
- **DeepSeek Pro / max**: critical audits or complexity escalation.

Fallback is disabled by default. A Pro failure is not silently replaced by a
Flash or mock result. Real API tests require an explicit environment opt-in and
command flag; CI never calls the provider.

See [DeepSeek Routing](docs/DEEPSEEK_ROUTING.md).

## Evidence and Human Review

Evidence-backed fields retain source quotes, PDF page indices, printed page
labels, table-cell links, and lineage identifiers. Validation separates:

- API/provider success;
- response parsing;
- Pydantic/schema contract;
- evidence sufficiency and support;
- Gold assertion status;
- machine audit verdict; and
- human review state.

The current local release state is:

```text
reviewed_formal_only
active_releases = 25
review_authority = 6 human_roundtrip + 19 ai_final_delegated
public_deployment = false
```

Unresolved and quarantined records remain outside the formal database. No claim
is made that all document types have reached unattended quantitative extraction
or `modeling_ready`. See
[Human Review Workflow](docs/HUMAN_REVIEW_WORKFLOW.md).

## Quick Start

Requirements:

- Python 3.11 or newer;
- Git;
- optional Docker Compose.

```bash
git clone git@github.com:Shengwei-Zhang/aquapu_copilot.git
cd aquapu_copilot

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

Prepare the synthetic demonstration environment:

```bash
python scripts/generate_demo_data.py
python scripts/seed_database.py
python scripts/ingest_demo_documents.py
```

Run the backend and frontend in separate terminals:

```bash
uvicorn backend.main:app --reload --port 8000
```

```bash
streamlit run frontend/app.py --server.port 8501
```

Open:

- Streamlit: <http://localhost:8501>
- FastAPI docs: <http://localhost:8000/docs>
- Health check: <http://localhost:8000/api/v1/health>
- Persistence readiness: <http://localhost:8000/api/v1/ready>
- Literature jobs: <http://localhost:8000/api/v1/literature/jobs>
- Structured literature catalog: <http://localhost:8000/api/v1/literature/catalog>
- Human-reviewed releases: <http://localhost:8000/api/v1/literature/releases>
- Hybrid formal-entity search: <http://localhost:8000/api/v1/literature/search?query=peel>

Run the source-only quality checks:

```bash
pytest -m "not deepseek_smoke"
ruff check .
mypy backend scripts
```

Tests marked `pilot_assets` are skipped when local, non-public pilot artifacts
are unavailable.

## Docker Deployment

Docker Compose provides a local private deployment; it is not evidence of a
public or enterprise production deployment. The backend readiness check verifies
both SQLite and the formal Chroma collection. Local MiniLM embeddings are the
default so the query embedding contract matches the persisted formal index.

```bash
docker compose config
docker compose up --build
```

Docker defaults to `PUBLIC_DEMO=true` (read-only). For a private writable
deployment, set `PUBLIC_DEMO=false` and configure the same strong
`AQUAPU_API_TOKEN` for backend and frontend. Production writes fail closed when
the token is absent.

Default ports:

- backend: `8000`
- frontend: `8501`

The Compose stack uses the mock LLM provider and a local `./data` volume. A
production design would replace local SQLite, ChromaDB, and artifact directories
with managed PostgreSQL, a vector service, object storage, authentication, and
operational monitoring.

## CLI Commands

Inspect the CLI:

```bash
python -m backend.cli --help
```

Safe route-policy dry run:

```bash
python -m backend.cli llm route validate
```

Process one non-Pilot corpus document (defaults to a no-provider dry run):

```bash
python -m backend.cli literature process-one --help
python -m backend.cli literature process-one \
  --document-id LIT-1424950D5CED \
  --mode dry-run
```

Use `--mode mock --resume` to validate local parsing, checkpoints, routing,
validation, audit packaging, review export, and reporting without a billable
provider call. Mock artifacts are isolated and are never analysis-, modeling-,
or release-eligible. Real mode processes only one document and is refused
unless `--allow-real-api`, `AQUAPU_ALLOW_REAL_API=true`, a DeepSeek API key, and
all three call/input/output hard limits are present. Non-Gold documents report
`gold_status=not_available`; the command never invents a Gold pass.

Inspect the Literature V2 corpus safely:

```bash
python -m backend.cli literature corpus validate-manifest \
  --manifest data/real_data/literature/01_manifest/corpus_manifest.csv
python -m backend.cli literature corpus inventory \
  --manifest data/real_data/literature/01_manifest/corpus_manifest.csv \
  --dry-run
python -m backend.cli literature corpus parse-one \
  --manifest data/real_data/literature/01_manifest/corpus_manifest.csv \
  --document-id PAT-XXXXXXXXXXXX \
  --mode dry-run
```

`parse-one` accepts only `dry-run` and `mock-local` in this phase; `real` is
refused. There is intentionally no full-corpus parse command.

Run Literature V2 Stage 2 for one non-Gold document:

```bash
python -m backend.cli literature corpus profile-one \
  --document-id LIT-XXXXXXXXXXXX --mode dry-run
python -m backend.cli literature corpus classify-one \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
python -m backend.cli literature corpus stage2-report \
  --document-id LIT-XXXXXXXXXXXX --mode mock-local
```

Stage 2 uses DeepSeek for semantic profiling, section mapping, table semantics,
and chunk classification while Python retains deterministic parsing,
provenance, dynamic model-context checks, validation, cache, checkpoint, and
write safety. Real mode is explicitly gated
and limited to one document; see
[Literature V2 Stage 2](docs/LITERATURE_V2_STAGE2.md).

Artifact operations:

```bash
python -m backend.cli artifacts list
python -m backend.cli artifacts resolve extraction_review
python -m backend.cli artifacts validate
```

The following pilot commands require legally supplied local source documents
and locally generated pilot artifacts, which are intentionally not distributed:

```bash
python -m backend.cli literature report
python -m backend.cli literature review export
python -m backend.cli literature review validate
python -m backend.cli literature review sync
python -m backend.cli literature review apply --validate-only
```

## API Endpoints

Core endpoints:

- `GET /api/v1/health`
- `GET /api/v1/experiments`
- `POST /api/v1/experiments/import/preview`
- `POST /api/v1/experiments/import`
- `POST /api/v1/documents/preview`
- `POST /api/v1/documents/ingest`
- `POST /api/v1/assistant/query`
- `GET /api/v1/analytics/properties/{target}`
- `POST /api/v1/models/train`
- `POST /api/v1/recommendations/generate`
- `POST /api/v1/reports/generate`

Read-only pilot operations:

- `GET /api/v1/literature/pilot/status`
- `GET /api/v1/literature/documents/{document_id}/review-summary`
- `GET /api/v1/literature/review/queue`
- `GET /api/v1/llm/routing/policy`
- `GET /api/v1/artifacts/current`

Pilot endpoints require local pilot artifacts and do not trigger provider calls,
database writes, or PDF re-extraction.

## Evaluation Results

The local RC validation snapshot recorded:

- Gold assertions: `179/179`;
- tests: `223 passed`;
- optional real-provider smoke test: `1 skipped`;
- routing policy: `ds-routing-v1.2`;
- pilot machine ready: `true`;
- pilot human approved: `false`; and
- release candidate status: `ready_for_human_review`.

The source-only public checkout passes its deterministic suite while skipping
tests that explicitly require non-public pilot artifacts. Evaluation is
software and traceability validation, not scientific or industrial validation.

See [Evaluation](docs/EVALUATION.md).

## Project Structure

```text
backend/
  api/             FastAPI routers
  core/            settings, logging, database
  domain/          Pydantic and SQLModel contracts
  llm/             providers and scenario routing
  repositories/    persistence boundaries
  services/        business and literature workflows
  prompts/         versioned extraction prompts
frontend/          Streamlit application
config/            routing policy
scripts/           setup, evaluation, and compatibility entry points
tests/             unit, integration, and API tests
evaluation/        compact Gold and evaluation inputs
data/demo/         synthetic demonstration data
docs/              architecture, policy, evaluation, and workflow docs
```

## Data and Copyright Notice

The repository does not distribute original research papers, user uploads,
private corpora, review workbooks, provider responses, databases, vector
indexes, or trained model artifacts.

Users must supply documents they are legally entitled to process. Synthetic
demo records are for software demonstration only. Gold files contain compact
assertions and minimal test evidence, not full papers. Extraction results remain
unapproved until human review.

See [Data Policy](docs/DATA_POLICY.md) and
[Responsible Use](docs/RESPONSIBLE_USE.md).

## Current Limitations

- No enterprise authentication, authorization, or multi-tenant isolation.
- No ELN/LIMS or instrument integration.
- No OCR guarantee for scanned or handwritten documents.
- No large-scale corpus approval.
- No production deployment or operational SLOs.
- No large-scale model training.
- Small-sample baseline models are exploratory.
- Uncertainty and OOD signals are not calibrated safety guarantees.
- Human approval is incomplete; data remains
  `excluded_pending_human_review`.

## Roadmap

- Add authenticated PostgreSQL and object-storage deployment.
- Integrate a managed vector database and observability.
- Add licensed corpus onboarding and OCR quality gates.
- Complete human approval for the pilot and publish only aggregate evidence.
- Add experiment/version lineage for ELN integration.
- Expand leakage-safe modeling after data reaches a separately reviewed
  `modeling_ready` state.
- Add genuine product screenshots after a public demo is available.

## License

Released under the [MIT License](LICENSE).

Contributions are welcome under [CONTRIBUTING.md](CONTRIBUTING.md). Please report
security issues according to [SECURITY.md](SECURITY.md).
