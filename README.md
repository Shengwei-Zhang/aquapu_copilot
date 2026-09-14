# AquaPU R&D Copilot

**Evidence-grounded literature extraction, structured retrieval, analytics, and RAG for waterborne polyurethane adhesive R&D.**

AquaPU transforms journal articles, patents, theses, experiment tables, and laboratory reports into two deliberately separated data products:

- **formal high-precision data**: evidence-, schema-, relation-, and review-validated entities that can be searched and analyzed;
- **unresolved/quarantine sidecars**: source-grounded records whose evidence or dependencies remain incomplete and must not be presented as formal facts.

The application combines Streamlit, FastAPI, SQLite, ChromaDB, deterministic Python validation, and the DeepSeek API. It supports native local execution, Docker Compose, and direct IP-and-port deployment on Alibaba Cloud ECS.

> **Product boundary:** AquaPU is suitable for controlled literature search, evidence inspection, formulation/process/method/measurement browsing, and human-assisted R&D analysis. It is not an autonomous chemist and does not replace laboratory validation, safety review, regulatory approval, or industrial scale-up.

## Contents

- [1. Capabilities](#1-capabilities)
- [2. Data authority: formal, real full text, synthetic, and legacy](#2-data-authority-formal-real-full-text-synthetic-and-legacy)
- [3. Current local data snapshot](#3-current-local-data-snapshot)
- [4. Product pages](#4-product-pages)
- [5. Architecture](#5-architecture)
- [6. Literature pipeline](#6-literature-pipeline)
- [7. Formal entities and evidence gates](#7-formal-entities-and-evidence-gates)
- [8. DeepSeek routing and execution safety](#8-deepseek-routing-and-execution-safety)
- [9. RAG and the 384-dimensional vector contract](#9-rag-and-the-384-dimensional-vector-contract)
- [10. Local quick start](#10-local-quick-start)
- [11. Docker Compose](#11-docker-compose)
- [12. Alibaba Cloud ECS deployment](#12-alibaba-cloud-ecs-deployment)
- [13. dev → release → main workflow](#13-dev--release--main-workflow)
- [14. CLI, API, and validation](#14-cli-api-and-validation)
- [15. Data layout and backup](#15-data-layout-and-backup)
- [16. Troubleshooting](#16-troubleshooting)
- [17. Current limitations and release claims](#17-current-limitations-and-release-claims)
- [18. Documentation map](#18-documentation-map)
- [Core repository map](#core-repository-map)

## 1. Capabilities

### Core workflows

1. Upload and parse native-text PDF, DOCX, TXT, and Markdown files.
2. Identify document type, sections, tables, figures, examples, comparative examples, and bounded local context.
3. Send only frozen local context packs to DeepSeek for structured extraction, rather than asking a model to freely interpret a whole document.
4. Validate schemas, field codes, EvidenceAnchors, table cells, Samples, and TestMethod dependencies in Python.
5. Preserve incomplete records as explicit `unresolved` or `quarantined` outcomes.
6. Perform delegated AI review or an append-only human Excel round trip.
7. Explicitly publish the reviewed formal subset to SQLite and ChromaDB.
8. Browse Samples, FormulationFacts, ProcedureSteps, TestMethods, Measurements, and DerivedFeatures in the web application.
9. Run hybrid retrieval across real full-text chunks and released formal entities.
10. Explore formal data and find evidence-backed starting points for follow-up experiments.

### Fail-closed behavior

The production literature path does not silently:

- treat `reasoning_content` as a final answer;
- write empty, output-exhausted, or schema-invalid responses to the success cache;
- merge identical text from different locators;
- promote claims, background, references, or recommended ranges as executed facts;
- infer values from missing table cells, figure axes, or failed OCR;
- publish unresolved/quarantined records as formal entities;
- mix synthetic demonstration records with formal real-literature results; or
- convert an uploaded knowledge document into formal structured entities.

## 2. Data authority: formal, real full text, synthetic, and legacy

This distinction is fundamental to every UI and API result.

| Data plane | Real source? | Formal fact? | Purpose | Primary storage |
| --- | --- | --- | --- | --- |
| Formal reviewed literature | Yes | Yes | Entity search, analytics, Sample aggregation, authoritative RAG citations | SQLite `literature_releases`, `literature_entities`, `literature_evidence`; Chroma `literature_formal_entities` |
| Real full-text knowledge | Yes | No; source chunks only | Full-text RAG, source discovery, supporting context | SQLite `knowledge_documents`; Chroma `literature_chunks_real` |
| Unresolved/quarantine sidecar | Yes | No | Audit, repair, and evidence-gap review | `data/real_data/literature/**/revisions/` |
| Synthetic demonstration | No | No | UI, modeling, and recommendation demonstrations | Legacy experiment tables; Chroma `literature_chunks` |
| Legacy literature projection | Partly | No; sparse and below the current entity contract | Backward compatibility and historical audit | SQLite `experiments` |
| Newly uploaded knowledge document | Possibly | No | RAG chunk generation | `knowledge_documents` and Chroma |
| Newly uploaded literature job | Possibly | Not before review and release | Stage 1–4B extraction pipeline | Append-only artifacts and checkpoints |

Consequences:

- **Real source text is not the same as a formal structured fact.**
- Knowledge Document ingestion creates 384-dimensional RAG chunks; it does not create Samples, formulations, procedures, or Measurements.
- **Upload experiments** is the legacy CSV/XLSX Experiment importer, not the Literature V2 formal entity model.
- **Lab Report Extraction** is a review-first extraction path for laboratory reports.
- Use **Literature Extraction** and complete review plus explicit release to create formal entities from papers, patents, and theses.

## 3. Current local data snapshot

The following values were read from this workspace's `data/aquapu.db` and `data/chroma` on 2026-08-18. They are an operational snapshot, not hard-coded product guarantees. The private `data/` directory is not distributed by Git, so another installation may contain different counts.

### Active formal release plane

| Metric | Count |
| --- | ---: |
| Released documents | 25 |
| Formal entities | 542 |
| Samples | 102 |
| ExperimentSeries | 7 |
| FormulationFacts | 171 |
| ProcedureSteps | 52 |
| TestMethods | 92 |
| Measurements | 103 |
| DerivedFeatures | 15 |
| Formal EvidenceAnchors | 1,281 |
| Formal entity vectors | 542 |

### RAG and compatibility data

| Metric | Count |
| --- | ---: |
| Real full-text chunks | 590 |
| Knowledge Documents | 38: 30 real and 8 synthetic |
| Rows in legacy `experiments` | 212, including synthetic, legacy literature, and file import |
| Sparse legacy literature rows exposed by the UI | 31 |

Current formal counts must include only releases whose status is `released`. Superseded revisions remain available for lineage and must not be counted again.

## 4. Product pages

| Page | Primary data | Purpose |
| --- | --- | --- |
| Overview | SQLite, Chroma, runtime health | System status and summary |
| Data Ingestion | CSV/XLSX, lab reports, knowledge documents | Three distinct ingestion paths |
| Literature Extraction | Literature jobs, artifacts, reviews, and releases | End-to-end literature processing and formal catalog |
| Experiment Explorer | Formal release/entity by default; synthetic and legacy are explicit | Aggregate formal entities by canonical Sample and expose missing states |
| Property Analytics | Formal literature or explicit synthetic mode | Keep real and synthetic analytics isolated |
| Next Experiment Designer | Formal literature by default; optional synthetic demonstration | Return evidence-backed starting points without inventing missing formulation fields |
| Report Center | Database and model artifacts | Traceable report generation |
| R&D Assistant | Real full text, formal entities, or synthetic knowledge | DeepSeek RAG with citations and explicit insufficient-evidence behavior |

### The three Data Ingestion inputs are different

1. **Upload experiments** imports UTF-8 CSV/XLSX rows into the legacy Experiment schema.
2. **Lab Report Extraction** extracts reviewable fields from PDF/DOCX/TXT/MD reports.
3. **Upload knowledge documents** creates searchable RAG chunks only.

### Experiment Explorer semantics

- The default source is the active formal release/entity plane.
- A displayed literature experiment is anchored by a canonical Sample.
- Document-level context is not guessed onto a Sample.
- Missing FormulationFacts, ProcedureSteps, TestMethods, or Measurements remain explicitly missing.
- The 31 sparse legacy literature rows are visible only through the legacy archive and are not presented as complete formal experiments.

## 5. Architecture

```text
User browser
    │
    │  HTTP / direct IP and port
    ▼
┌───────────────────────────────────────────────────────────────────┐
│ Streamlit Web Application                                        │
│ Upload · Extraction Review · Experiment Explorer · Analytics      │
│ Evidence-backed Design · Reports · RAG Assistant                  │
└──────────────────────────────┬────────────────────────────────────┘
                               │  REST / JSON · /api/v1
                               ▼
┌───────────────────────────────────────────────────────────────────┐
│ FastAPI Application                                               │
│ Document Processing · Literature Pipeline · Python Validation     │
│ Human-review Gates · Formal Release · Search · RAG Orchestration   │
└──────────────────────────────┬────────────────────────────────────┘
                               │
                               ├── SQLite + SQLModel
                               │   Formal entities · metadata · lineage
                               │
                               ├── ChromaDB · 384-dimensional vectors
                               │   Full-text and formal-entity retrieval
                               │
                               ├── Append-only Artifact Storage
                               │   Sources · evidence · raw captures · QA
                               │
                               └── DeepSeek API
                                   Bounded extraction · relations · review
```

Core boundaries:

- **Streamlit** presents workflows and calls FastAPI; it never reads persistence directly.
- **FastAPI and Python services** own parsing, validation, review gates, release, retrieval, and orchestration.
- **SQLite/SQLModel** stores formal structured entities, metadata, lineage, and operational records.
- **ChromaDB** stores 384-dimensional vectors for real full text and released formal entities.
- **Artifact storage** preserves source-derived evidence, append-only stage outputs, raw provider captures, checkpoints, workbooks, and reports.
- **DeepSeek** receives bounded evidence packs for extraction or review suggestions; its output must pass deterministic Python validation before release.

See [Architecture](docs/ARCHITECTURE.md).

## 6. Literature pipeline

```mermaid
flowchart TD
    A["Upload and confirm source rights"] --> B["Stage 1 · native-text parse and OCR gate"]
    B --> C["Stage 2 · profile, section map, chunks, context packs"]
    C --> D["Stage 3A · entity extraction and completeness"]
    D --> E["Stage 3B · Sample, Series, Method, Measurement relations"]
    E --> F["Stage 3C · deterministic normalization and derived assessment"]
    F --> G["Stage 4A · review workbook"]
    G --> H["Stage 4B · AI suggestion and/or human round trip"]
    H --> I["Explicit release"]
    I --> J["SQLite formal entities and Chroma formal vectors"]
```

| Stage | Responsibility | DeepSeek use |
| --- | --- | --- |
| Stage 1 | Source SHA, legal basis, native text, pages, blocks, tables, OCR gate | None |
| Stage 2 | Document profile, section map, chunk classification, context packs | Bounded semantic tasks |
| Stage 3A | SampleMention, FormulationFact, ProcedureStep, TestMethod, Measurement candidates and completeness | Bounded extraction and audit |
| Stage 3B | Sample identity, ExperimentSeries, method identity, Measurement linkage | Genuine semantic relations |
| Stage 3C | Unit/value-basis gates, deterministic normalization, DerivedFeature trace | None by default |
| Stage 4A | Excel review workbook, Evidence_Index, read-only provenance | None |
| Stage 4B | LLM suggestions, human round trip, dependency reconciliation | Optional; suggestions are not human decisions |
| Release | Publish the reviewed subset to formal SQL and Chroma | None |

### Document-type rules

- Journals, patents, and theses share one entity contract but use different local semantic gates.
- Patent claims and background do not create executed facts.
- “The remainder is the same as Example X” must become an explicit inheritance relation.
- An override needs source-fact, replacement-fact, and inheritance evidence.
- Measurements and TestMethods are not automatically inherited.
- Scanned or otherwise OCR-required documents are marked `excluded_current_capability`; they are not silently degraded.

See [Production Literature Workflow](docs/PRODUCTION_LITERATURE_WORKFLOW.md).

## 7. Formal entities and evidence gates

Core hierarchy:

```text
Document
  └─ ExperimentSeries
      └─ Sample
          ├─ FormulationFact
          ├─ ProcedureStep
          └─ Measurement ── TestMethod
```

Formal publication enforces at least the following rules:

- A Sample needs identity evidence.
- A FormulationFact needs a canonical Sample and EvidenceAnchor.
- A ProcedureStep needs a Sample or ExperimentSeries assignment.
- A TestMethod needs evidence, and its identity distinguishes conditioning, substrate, rate, angle, temperature, standard, instrument, and value basis.
- A Measurement needs a canonical Sample, TestMethod, field code, and valid bound evidence.
- Formal Measurement orphan count must be zero.
- A DerivedFeature needs a formula, input entities, Sample, and complete evidence trace.
- `not_computable` belongs in an assessment sidecar, not as a computed formal feature.
- An unresolved relation does not create a formal edge.
- Dropped, claim-derived, secondary, figure-axis, or missing-cell values cannot be revived silently.

EvidenceAnchors retain source quotes, canonical locators, page/block/table/cell provenance, and source SHA. Identical text is an alias only when locator and quote-hash rules prove it.

Review authorities remain explicit:

- `llm_suggested` and `llm_validated_provisional` are model suggestions only.
- `human_roundtrip` comes from explicit human review fields.
- `ai_final_delegated` is bounded AI-delegated review and is never labeled `human_accepted`.
- Release is a separate action; a review artifact does not automatically enter the formal database.

See [Human Review Workflow](docs/HUMAN_REVIEW_WORKFLOW.md) and [Data Policy](docs/DATA_POLICY.md).

## 8. DeepSeek routing and execution safety

All provider execution follows:

```text
RoutedExecutor → DeepSeekRouter → DeepSeekClient
```

The versioned policy is defined in [config/deepseek_routing.yaml](config/deepseek_routing.yaml). The current version is `ds-routing-v1.4`.

- Deterministic IDs, joins, schema checks, units, and evidence checks remain in Python.
- Clear classification and simple structured extraction prefer Flash with thinking disabled.
- Complex identity, inheritance, relation, and evidence-review tasks use Pro with an explicitly selected thinking mode.
- Pro failures do not silently fall back to Flash, mock, or fabricated output.
- Formal jobs require an explicit calls/input/output planning budget. By default it is
  enforced as a hard cumulative ceiling; an explicitly confirmed continuous run may
  disable only those project-level cumulative gates while retaining usage accounting,
  provider per-request limits, checkpoints, and billing.
- Provider final content is atomically captured before parsing or business validation.
- Request SHA, cache key, route, thinking configuration, and evidence whitelist form the execution identity.
- Transport retry is reserved for network and approved transient HTTP failures.
- Schema, evidence, output-exhausted, and semantic failures are not disguised as transport retry.
- `reasoning_content` may be hashed for provenance, but is never used as the formal answer.

### Enabling the real DeepSeek API

`.env.example` defaults to the mock provider so installation and tests cannot produce accidental charges. A private real-provider environment can set:

```dotenv
LLM_PROVIDER=deepseek
DEEPSEEK_API_KEY=your-secret-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
AQUAPU_ALLOW_REAL_API=true
DEEPSEEK_MAX_CONCURRENCY=3
DEEPSEEK_FLASH_MAX_CONCURRENCY=4
DEEPSEEK_PRO_MAX_CONCURRENCY=3
DEEPSEEK_ALLOW_MODEL_FALLBACK=false
DEEPSEEK_ENABLE_REAL_API_TESTS=false
```

Production literature jobs keep one active document worker, while independent
Stage 2 and Stage 3A evidence packs run concurrently inside that document. The
defaults above are conservative for a single DeepSeek account; all three values
accept `1` through `8`. Start at `3/4/3`, monitor 429 responses and timeouts, and
reduce the limits before changing retry or semantic scope. Raw capture, usage
accounting, request identity, and atomic checkpoints remain fail-closed under
parallel execution. The optional continuous-run switch prevents a normal job from
pausing at its project-level cumulative estimate; it does not remove DeepSeek context
windows, per-response output limits, rate limits, account balance requirements, or
actual charges.

Never commit `.env`, API keys, sensitive full payloads, or raw provider responses.

Further reading:

- [DeepSeek Routing](docs/DEEPSEEK_ROUTING.md)
- [DeepSeek Model Routing](docs/DEEPSEEK_MODEL_ROUTING.md)
- [DeepSeek Literature Extraction](docs/DEEPSEEK_LITERATURE_EXTRACTION.md)

## 9. RAG and the 384-dimensional vector contract

Persisted Chroma indexes use **384-dimensional local embeddings**. `EMBEDDING_PROVIDER=local` must remain compatible with the existing index; a 1024-dimensional mock embedding cannot query a 384-dimensional collection.

| Collection | Contents | Authority |
| --- | --- | --- |
| `literature_chunks_real` | Real source-document chunks | Source retrieval, not formal facts |
| `literature_formal_entities` | Active released entities | Formal structured retrieval |
| `literature_chunks` | Synthetic/demo chunks | Demonstration data |
| `experiment_note_chunks` | Experiment notes | Compatibility/experiment retrieval |
| `safety_and_method_chunks` | Safety and method material | Specialized retrieval |

In real-literature mode, R&D Assistant searches both native source chunks and formal entities, then validates citations against an evidence whitelist. Insufficient evidence should produce a refusal or explicit uncertainty rather than a fabricated answer.

If the embedding implementation or source changes, rebuild the relevant knowledge collection from verified sources:

```bash
.venv/bin/python scripts/rebuild_vector_index.py \
  --collection literature_chunks_real
```

The formal entity collection is built by the release workflow; do not fabricate it with the knowledge-document rebuild tool.

## 10. Local quick start

### Requirements

- Python 3.11 or newer
- Git
- Optional Docker and Docker Compose v2
- A valid DeepSeek API key only for explicit real-provider execution

### Installation

```bash
git clone git@github.com:Shengwei-Zhang/aquapu_copilot.git
cd aquapu_copilot

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
cp .env.example .env
```

### Source/demo mode

```dotenv
PUBLIC_DEMO=true
LLM_PROVIDER=mock
EMBEDDING_PROVIDER=local
```

Generate the demonstration dataset when needed:

```bash
.venv/bin/python scripts/generate_demo_data.py
.venv/bin/python scripts/seed_database.py
.venv/bin/python scripts/ingest_demo_documents.py
```

### Start backend and frontend

Terminal 1:

```bash
source .venv/bin/activate
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Terminal 2:

```bash
source .venv/bin/activate
streamlit run frontend/app.py --server.address 127.0.0.1 --server.port 8501
```

Or use:

```bash
make run-backend
make run-frontend
```

Default URLs:

- Streamlit: <http://127.0.0.1:8501>
- Backend administration: <http://127.0.0.1:8000/admin/literature/jobs>
- Swagger: <http://127.0.0.1:8000/docs>
- Liveness: <http://127.0.0.1:8000/api/v1/live>
- Health: <http://127.0.0.1:8000/api/v1/health>
- Readiness: <http://127.0.0.1:8000/api/v1/ready>

`/live` and `/health` are non-blocking connectivity/configuration endpoints and do
not initialize Chroma or download an embedding model. `/ready` performs the full
database, vector-index, model, and storage readiness check; its first call can take
longer while the local MiniLM model is populated in the Docker model-cache volume.

If port 8501 is already used, run Streamlit on 8502 or set `FRONTEND_PORT=8502` for Docker.

### Private writable mode

The application currently has no end-user login page. `AQUAPU_API_TOKEN` is a service token between Streamlit and FastAPI; it is not user identity management.

Generate a token:

```bash
openssl rand -hex 32
```

Configure `.env`:

```dotenv
PUBLIC_DEMO=false
AQUAPU_API_TOKEN=replace-with-a-long-random-token
LLM_PROVIDER=deepseek
EMBEDDING_PROVIDER=local
DEEPSEEK_API_KEY=your-secret-key
AQUAPU_ALLOW_REAL_API=true
```

Without user authentication, do not expose a writable instance to the whole Internet. At minimum, restrict source IPs in the cloud security group. Public demonstrations should normally use `PUBLIC_DEMO=true`.

## 11. Docker Compose

The Compose stack runs two non-root containers:

- `aquapu-backend`: FastAPI on container port 8000;
- `aquapu-frontend`: Streamlit on container port 8501.

The default Compose profile is a private local development deployment bound to
`127.0.0.1`. It starts without an API token so the backend administration page can
create and manage tasks locally. A server deployment must explicitly set
`APP_ENV=production`, configure a non-empty `AQUAPU_API_TOKEN`, and choose which
interfaces may be exposed. Set `PUBLIC_DEMO=true` to disable write operations for a
public read-only demo.

DeepSeek execution still requires a valid `DEEPSEEK_API_KEY`, the real-provider gate,
and an explicit billed-run confirmation. `./data` is bind-mounted to `/app/data`;
the local embedding-model cache is kept in the Docker-managed
`aquapu-model-cache` volume.

```bash
cp .env.example .env
docker compose config --quiet
make docker-up
docker compose ps
```

To run only the FastAPI service and its backend administration page:

```bash
make docker-admin-up
```

Both commands build the required image, start it in the background, and wait for the
lightweight process-liveness check. This avoids loading or downloading the embedding
model inside Docker's recurring health probe. Open:

- backend administration: <http://127.0.0.1:8000/admin/literature/jobs>;
- backend API documentation: <http://127.0.0.1:8000/docs>; and
- full-stack frontend: <http://127.0.0.1:8501> (after `make docker-up`).

Use `make docker-logs` for recent container logs and `make docker-down` to stop the
stack while preserving application data.

These Make targets require Docker Compose v2 with support for `docker compose up
--wait`. Check availability with `docker compose up --help` before deploying on an
older server image.

### Docker build cache

The backend and frontend images install third-party Python dependencies before
copying application source code. The dependency layer is keyed by
`pyproject.toml`, so ordinary changes under `backend/`, `frontend/`, or
`config/` reuse the existing pip layer instead of downloading and reinstalling
the environment.

- The first build still installs all dependencies.
- A source-only rebuild should show the dependency-install step as `CACHED`.
- Changing `pyproject.toml` intentionally rebuilds the dependency layer.
- `docker compose build --no-cache` and `docker builder prune` deliberately
  discard this benefit and should not be used for routine deployments.
- If buildx is not installed, prefix Compose commands with
  `COMPOSE_BAKE=false` to suppress the Bake warning; layer caching still works.

For a normal server update:

```bash
git pull origin main
COMPOSE_BAKE=false docker compose up -d --build
docker compose ps
```

When only the frontend changed and the backend container is already healthy:

```bash
COMPOSE_BAKE=false docker compose build aquapu-frontend
docker compose up -d --no-deps aquapu-frontend
```

Verify:

```bash
curl --fail http://127.0.0.1:8000/api/v1/ready
curl --fail http://127.0.0.1:8501/_stcore/health
```

Stop services while preserving data:

```bash
docker compose down
```

Do not use `docker compose down -v` to remove persistent volumes, and do not overwrite SQLite/Chroma while the application is writing.

Optional port overrides:

```dotenv
BACKEND_BIND_HOST=127.0.0.1
BACKEND_PORT=8000
FRONTEND_BIND_HOST=127.0.0.1
FRONTEND_PORT=8501
```

Keep the backend on loopback for local administration. On a remote host, prefer an SSH
tunnel for port 8000. Set `FRONTEND_BIND_HOST=0.0.0.0` only when the frontend must be
reachable through a suitably restricted firewall or security group.

## 12. Alibaba Cloud ECS deployment

This procedure targets Ubuntu, no domain name, and direct access through `http://SERVER_IP:8501`.

### 12.1 Install Docker

```bash
sudo apt update
sudo apt install -y docker.io docker-compose-v2
sudo systemctl enable --now docker
docker --version
docker compose version
```

If `docker-compose-v2` is unavailable in the distribution repository, install the Compose plugin from Docker's official repository. Do not mix Compose v2 with the obsolete Python `docker-compose` package.

### 12.2 Deploy only `main` on the server

```bash
cd /opt/aquapu_copilot
git switch main
git pull --ff-only origin main
```

Do not edit or commit application code directly on the server's `main` branch. Development and release validation belong on local dev/release branches.

### 12.3 Synchronize private data from macOS

Git excludes the database, source documents, review workbooks, Chroma, and provider artifacts. A code pull therefore needs a separate data snapshot.

Stop server writers first:

```bash
ssh -p 22122 root@SERVER_IP \
  'cd /opt/aquapu_copilot && docker compose stop'
```

Dry run from the Mac:

```bash
rsync -avn --itemize-changes \
  -e "ssh -p 22122" \
  --exclude='.DS_Store' \
  --no-owner --no-group \
  /Users/USER/code/LLM-Material/data/ \
  root@SERVER_IP:/opt/aquapu_copilot/data/
```

Apply after inspection:

```bash
rsync -av --progress \
  -e "ssh -p 22122" \
  --exclude='.DS_Store' \
  --no-owner --no-group \
  /Users/USER/code/LLM-Material/data/ \
  root@SERVER_IP:/opt/aquapu_copilot/data/
```

Important details:

- do not put a space before the colon in `root@SERVER_IP:`;
- the system macOS rsync is old and does not support `--info=progress2`; use `--progress`;
- do not use `--delete` for the first synchronization;
- synchronize SQLite, Chroma, and the artifact tree as one consistent snapshot; and
- repair ownership before start if the remote files appear as `501:staff`.

```bash
ssh -p 22122 root@SERVER_IP \
  'chown -R 1000:1000 /opt/aquapu_copilot/data'
```

The backend image runs as UID/GID `1000:1000`. A macOS `rsync -a` transfer that
preserves `501:staff` ownership can leave historical data readable but make new
literature uploads, job artifacts, SQLite, or Chroma unwritable. The readiness
endpoint now reports `storage_write_ready=false` and names each affected mount;
the upload API returns an actionable HTTP 507 instead of an opaque HTTP 500.
Always use `--no-owner --no-group` and run the ownership repair after migrating
an existing snapshot.

### 12.4 Server `.env`

Create `/opt/aquapu_copilot/.env`; never commit it:

```dotenv
APP_ENV=production
PUBLIC_DEMO=false
AQUAPU_API_TOKEN=replace-with-a-long-random-token
LLM_PROVIDER=deepseek
EMBEDDING_PROVIDER=local
DEEPSEEK_API_KEY=your-secret-key
AQUAPU_ALLOW_REAL_API=true
DEEPSEEK_ALLOW_MODEL_FALLBACK=false
BACKEND_PORT=8000
BACKEND_BIND_HOST=127.0.0.1
FRONTEND_PORT=8501
FRONTEND_BIND_HOST=0.0.0.0
```

For a public read-only demonstration, set `PUBLIC_DEMO=true` and disable unnecessary write paths.

### 12.5 Docker Hub timeout

Alibaba Cloud may time out while resolving `registry-1.docker.io`. Obtain a personal accelerator URL from Alibaba Cloud Container Registry and configure `/etc/docker/daemon.json`:

```json
{
  "registry-mirrors": ["https://YOUR-ACCELERATOR.mirror.aliyuncs.com"]
}
```

Then run:

```bash
sudo systemctl daemon-reload
sudo systemctl restart docker
docker pull python:3.11-slim
```

The message `Docker Compose is configured to build using Bake, but buildx isn't installed` is a build-capability warning. Install buildx or temporarily use:

```bash
COMPOSE_BAKE=false docker compose up -d --build
```

### 12.6 Start and verify

When only `.env` changed, recreate the containers without rebuilding the image:

```bash
cd /opt/aquapu_copilot
docker compose up -d --force-recreate aquapu-backend aquapu-frontend
```

For a code update, build and start the stack, then verify both services:

```bash
cd /opt/aquapu_copilot
docker compose up -d --build
docker compose ps
docker compose logs --tail=200 aquapu-backend
docker compose logs --tail=200 aquapu-frontend
curl --fail http://127.0.0.1:8000/api/v1/live
curl --fail http://127.0.0.1:8000/api/v1/health
curl --fail http://127.0.0.1:8000/api/v1/ready
curl --fail http://127.0.0.1:8501/_stcore/health
```

The readiness JSON must include all three persistence gates:

```json
{
  "database_ready": true,
  "vector_store_ready": true,
  "storage_write_ready": true
}
```

If `storage_write_ready` is false, repair the bind mounts before recreating the
stack:

```bash
cd /opt/aquapu_copilot
mkdir -p data
chown -R 1000:1000 data
COMPOSE_BAKE=false docker compose up -d --build --force-recreate
```

For a writable DeepSeek deployment, the non-secret health response must report
`"llm_provider":"deepseek"`, `"generation_ready":true`, and
`"real_api_enabled":true`. The API key itself is never returned.

Alibaba Cloud security-group guidance:

- allow TCP 8501 only from intended client IP ranges;
- keep 8000 local/private rather than exposing it directly;
- allow SSH 22122 only from management IPs; and
- without user authentication, do not expose a writable 8501 service to `0.0.0.0/0`.

Open:

```text
http://SERVER_IP:8501
```

Keep the backend administration port private. From an administrator workstation,
open an SSH tunnel and then use the local URL:

```bash
ssh -N -L 8000:127.0.0.1:8000 -p 22122 root@SERVER_IP
```

```text
http://127.0.0.1:8000/admin/literature/jobs
```

## 13. dev → release → main workflow

| Branch | Purpose | Server branch? |
| --- | --- | --- |
| `dev` | Daily development, fixes, and features | No |
| `release` | Integration, UI, and end-to-end release validation | No |
| `main` | GitHub default, final publication, Alibaba Cloud pull | Yes |

Recommended flow:

```text
dev
  → pull request / merge
release
  → full validation
  → pull request / merge
main
  → Alibaba Cloud git pull --ff-only
```

Development:

```bash
git switch dev
git pull --ff-only origin dev
# edit, validate, commit
git push origin dev
```

Release validation:

```bash
git switch release
git pull --ff-only origin release
# merge the dev PR and run the full validation suite
```

Production update after `main` is approved:

```bash
cd /opt/aquapu_copilot
git switch main
git pull --ff-only origin main
docker compose up -d --build
```

Protect `release` and `main`, require checks, and disable force pushes. Application code moves through Git; private data moves through a separate snapshot/rsync channel.

## 14. CLI, API, and validation

### CLI

```bash
.venv/bin/python -m backend.cli --help
.venv/bin/python -m backend.cli literature --help
.venv/bin/python -m backend.cli artifacts --help
.venv/bin/python -m backend.cli llm --help
```

Read-only validation:

```bash
.venv/bin/python -m backend.cli llm route validate
.venv/bin/python -m backend.cli artifacts validate
```

Artifact inspection:

```bash
.venv/bin/python -m backend.cli artifacts list
.venv/bin/python -m backend.cli artifacts resolve extraction_review
```

Inspect the current one-document contract before executing it:

```bash
.venv/bin/python -m backend.cli literature process-one --help
```

Real provider execution requires the environment gate, explicit real mode, billing
confirmation, and a calls/input/output planning budget. The web application obtains a
task-sized recommendation from
`GET /api/v1/literature/jobs/{job_id}/budget-estimate`. The start/resume contract keeps
`enforce_cumulative_budget=true` by default; setting it to `false` is an explicit,
per-run opt-out from the project's cumulative stop thresholds, not from provider limits
or billing. Supplying an API key alone does not bypass these controls.

### Common API endpoints

The runtime OpenAPI document at <http://127.0.0.1:8000/docs> is authoritative. Common endpoints include:

The backend-hosted literature task console is available at
<http://127.0.0.1:8000/admin/literature/jobs>. It uses same-origin relative API paths,
keeps destructive task administration out of the Streamlit product UI, and supports
upload/create, list/detail reads, bounded start/resume state transitions, and confirmed
hard deletion. Opening <http://127.0.0.1:8000> redirects to this console.

- `GET /api/v1/health`
- `GET /api/v1/ready`
- `GET /api/v1/experiments`
- `POST /api/v1/experiments/import/preview`
- `POST /api/v1/experiments/import`
- `POST /api/v1/documents/preview`
- `POST /api/v1/documents/ingest`
- `POST /api/v1/assistant/query`
- `POST /api/v1/literature/jobs`
- `GET /api/v1/literature/jobs`
- `GET /api/v1/literature/jobs/{job_id}`
- `DELETE /api/v1/literature/jobs/{job_id}`
- `GET /api/v1/literature/jobs/{job_id}/budget-estimate`
- `POST /api/v1/literature/jobs/{job_id}/start`
- `POST /api/v1/literature/jobs/{job_id}/resume`
- `GET /api/v1/literature/catalog`
- `GET /api/v1/literature/releases`
- `GET /api/v1/literature/search?query=peel`
- `POST /api/v1/models/train`
- `POST /api/v1/recommendations/generate`
- `POST /api/v1/reports/generate`

### Quality checks

```bash
.venv/bin/python -m pytest -m "not deepseek_smoke"
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy backend scripts
.venv/bin/python -m backend.cli llm route validate
.venv/bin/python -m backend.cli artifacts validate
docker compose config --quiet
```

Real DeepSeek smoke tests are disabled by default to prevent accidental billing. Passing software tests demonstrates contract and traceability behavior, not scientific or industrial validity.

## 15. Data layout and backup

Filesystem settings in `.env` may be project-relative. They are resolved against the
checkout root rather than the shell's current working directory. Persisted literature
job paths are stored project-relative and restored at runtime, so moving the complete
checkout together with `data/` does not bind jobs to the previous machine path. Relative
SQLite `DATABASE_URL` values follow the same rule. External database URLs and deliberately
absolute paths remain unchanged.

```text
data/
  aquapu.db                         SQLite database
  chroma/                           384-dimensional persistent vectors
  uploads/                          general uploads
  reports/                          generated reports
  models/                           model artifacts
  real_data/literature/
    01_manifest/                    corpus manifest
    02_parsed/                      Stage 1 parse artifacts
    03_stage2/                      profile, sections, chunks, context packs
    04_stage3a/                     extraction candidates and completeness
    05_stage3b/                     relation resolution and formal candidates
    07_stage3c/                     normalization and derived assessment
    08_stage4a/                     review workbooks
    10_stage4b1/                    AI/human review revisions
    11_scale_readiness/             pilot, canary, and production reports
    12_jobs/                         uploaded job state
    12_uploads/                      uploaded literature sources
    13_releases/                     release manifests
```

Git intentionally excludes:

- original papers, patents, and theses;
- `data/real_data`;
- SQLite, Chroma, models, reports, uploads, and workbooks;
- raw provider responses; and
- `.env` and API keys.

A consistent private backup should include:

1. `data/aquapu.db`;
2. `data/chroma/`;
3. `data/real_data/literature/`;
4. the corresponding Git commit SHA; and
5. a protected `.env` backup outside normal code/log storage.

Stop writers before backup or synchronization. Copying only SQLite without Chroma/release manifests—or only Chroma without SQL lineage—does not produce a complete restore point.

## 16. Troubleshooting

### A Knowledge Document is indexed, but no structured facts exist

Knowledge ingestion creates RAG chunks only. Run the document through Literature Extraction Stage 2–4B and explicitly release the validated subset.

### Samples and TestMethods exist, but Measurements remain zero

A Measurement also needs sample linkage, method linkage, field code, value/unit, EvidenceAnchor, and table/cell provenance. Any unresolved dependency keeps it quarantined.

### Experiment Explorer contains many blank fields

The formal view does not guess document-level context onto a Sample. A blank or missing-state badge means the corresponding formal entity was not evidence-closed.

### Why not label everything simply “real” or “synthetic”?

Real data still contains two authority levels: released structured facts and unreleased source-text chunks. The UI may simplify the choice, but provenance must preserve formal, full-text, and legacy origins.

### RAG answers a question, but the formal table has no corresponding fact

RAG may retrieve a statement from a real source chunk. It becomes a formal entity only after structured extraction, relation validation, review, and release.

### `Expected embedding dimension 384, got 1024`

Set:

```dotenv
EMBEDDING_PROVIDER=local
```

Then rebuild the affected collection from verified sources. Never mix 1024-dimensional mock vectors with the 384-dimensional local index.

### Docker cannot pull `python:3.11-slim`

Configure an Alibaba Cloud registry accelerator, restart Docker, and verify with `docker pull python:3.11-slim`. This is a registry/network issue rather than an application error.

### A container cannot write `data/`

The images run as a non-root `appuser`. Repair ownership after data synchronization;
the embedding cache itself is stored in a Docker-managed volume:

```bash
sudo mkdir -p data
sudo chown -R 1000:1000 data
```

### Streamlit reports that the backend is unavailable

```bash
docker compose ps
docker compose logs --tail=200 aquapu-backend
curl --fail http://127.0.0.1:8000/api/v1/ready
```

Inside Compose, the frontend uses `http://aquapu-backend:8000`, not its own `localhost:8000`.

### rsync tries port 22 instead of 22122

```bash
rsync -av --progress -e "ssh -p 22122" LOCAL_DATA/ \
  root@SERVER_IP:/opt/aquapu_copilot/data/
```

### Confirm that a test did not call DeepSeek

Inspect job usage reports, the routing log, and the raw-response tree. Normal tests use `LLM_PROVIDER=mock` with `DEEPSEEK_ENABLE_REAL_API_TESTS=false`.

## 17. Current limitations and release claims

- There is no end-user login, role-based access control, or multi-tenant isolation.
- SQLite and local Chroma are suitable for controlled single-host deployment, not a high-availability cluster.
- Scanned and handwritten documents remain outside the current no-OCR capability.
- Not every document produces formal quantitative Measurements.
- Entity counts do not imply that every fact in every document has been extracted.
- DerivedFeatures are computed only when inputs, formula, Sample, and evidence trace are complete.
- Baseline modeling, uncertainty, and OOD signals are exploratory rather than safety guarantees.
- Next Experiment Designer returns evidence-backed starting points or hypotheses, not complete executable formulations.
- R&D Assistant answers must be checked against cited sources.
- An Internet-facing writable deployment without user authentication creates abuse, billing, and data-leakage risk.
- Database publication and release attestation remain explicit operations.

Appropriate current claims:

- **Supported:** formal literature search, entity browsing, evidence inspection, controlled RAG, and human-assisted analysis.
- **Conditionally supported:** private literature upload, DeepSeek extraction, and review.
- **Not supported as a claim:** unattended quantitative extraction for the entire corpus, autonomous formulation decisions, industrial validation, or regulatory compliance.

## 18. Documentation map

### Current product and operations

- [Architecture](docs/ARCHITECTURE.md)
- [Configuration map](config/README.md)
- [Implementation specification](docs/PROJECT_SPEC.md)
- [Production Literature Workflow](docs/PRODUCTION_LITERATURE_WORKFLOW.md)
- [Real Literature Pipeline](docs/REAL_LITERATURE_PIPELINE.md)
- [Human Review Workflow](docs/HUMAN_REVIEW_WORKFLOW.md)
- [DeepSeek Routing](docs/DEEPSEEK_ROUTING.md)
- [Data Card](docs/DATA_CARD.md)
- [Data Policy](docs/DATA_POLICY.md)
- [Model Card](docs/MODEL_CARD.md)
- [Responsible Use](docs/RESPONSIBLE_USE.md)

### Stage contracts

- [Literature V2 Stage 2](docs/LITERATURE_V2_STAGE2.md)
- [Literature V2 Stage 3A](docs/LITERATURE_V2_STAGE3A.md)
- [Literature V2 Stage 3B](docs/LITERATURE_V2_STAGE3B.md)
- [Literature V2 Stage 3C](docs/LITERATURE_V2_STAGE3C.md)
- [Literature V2 Stage 4A](docs/LITERATURE_V2_STAGE4A.md)
- [Literature V2 Stage 4B-1](docs/LITERATURE_V2_STAGE4B1.md)

### Historical snapshots

- [Local Deployment Acceptance](docs/LOCAL_DEPLOYMENT_ACCEPTANCE_2026-08-15.md)
- [Pre-release Hardening](docs/PRE_RELEASE_HARDENING_2026-08-15.md)
- [Archived specifications](docs/archive/README.md)

## Core repository map

```text
AquaPU-Copilot/
├── backend/                         # FastAPI and Python application core
│   ├── api/                         # REST endpoints and dependency wiring
│   ├── domain/                      # Pydantic/SQLModel data contracts
│   ├── services/                    # Validation, search, analytics, RAG, reports
│   │   └── literature/              # Stage 1–4B extraction and review pipeline
│   ├── repositories/                # SQLite persistence boundary
│   ├── llm/                         # DeepSeek client, routing, cache, budgets
│   └── prompts/                     # Versioned extraction/review prompts
├── frontend/                        # Streamlit web application
├── config/                          # Routing and extraction configuration
├── scripts/                         # Operations, ingestion, evaluation, maintenance
├── tests/                           # Unit, API, and integration tests
├── evaluation/                      # Gold assertions and RAG evaluation inputs
├── data/                            # Private runtime data; Git-ignored
│   ├── aquapu.db                    # Formal and operational SQLite data
│   ├── chroma/                      # 384-dimensional vector indexes
│   └── real_data/literature/        # Evidence and append-only Stage 1–release artifacts
├── docs/                            # Architecture, workflow, data, and model documentation
├── docker-compose.yml               # One-command backend/frontend deployment
├── Dockerfile.backend               # FastAPI container
├── Dockerfile.frontend              # Streamlit container
├── pyproject.toml                   # Dependencies and Python tool configuration
└── .env.example                     # Safe runtime configuration template
```

Detailed implementation files remain discoverable in the source tree and in
[Architecture](docs/ARCHITECTURE.md); the primary README intentionally shows
only core technologies and functional boundaries.

## Data and copyright

The repository does not distribute original papers, user uploads, private corpora, review workbooks, provider responses, databases, vector indexes, or model artifacts. Users must have the legal right to process and deploy their source documents.

Synthetic demo records are for software demonstration only. Gold files contain compact assertions and minimal test evidence, not complete papers. Formal releases remain subject to source licenses, privacy, trade-secret rules, and organizational data governance.

## License

Released under the [MIT License](LICENSE). See [CONTRIBUTING.md](CONTRIBUTING.md) for contributions and [SECURITY.md](SECURITY.md) for security reporting.
