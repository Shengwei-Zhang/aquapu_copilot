# AquaPU R&D Copilot

Evidence-grounded literature extraction, retrieval, analytics, and RAG for waterborne polyurethane adhesive R&D.

AquaPU turns native-text papers, patents, theses, and laboratory reports into searchable evidence and reviewable structured records. It combines a Streamlit frontend, FastAPI backend, SQLite, ChromaDB, deterministic validation, and optional DeepSeek calls.

> **Scope:** This is a controlled research-support tool. Its outputs do not replace laboratory replication, safety review, regulatory approval, or industrial scale-up.

## Capabilities

- Upload native-text PDF, DOCX, TXT, and Markdown documents.
- Extract candidate samples, formulations, procedures, test methods, measurements, and relations from bounded source context.
- Propose sample-bound formulation facts and measurements directly from native PDF sample grids with explicit, unit-bearing headers. Each value cites its printed cell, sample, and column headers.
- Bind ingredients to document-local definitions and a reviewed material identity registry (`backend/registry/material_identities.json`, with PubChem CID, SMILES, and InChIKey where verified).
- Validate schemas, evidence anchors, table cells, and entity dependencies in Python.
- Keep incomplete results in unresolved or quarantine sidecars.
- Run resumable literature jobs with checkpoints, run locks, batches, budgets, and progress reporting. An optional, explicitly confirmed DeepSeek assessment samples the article to estimate the remaining call budget.
- Review through delegated AI decisions or an append-only human Excel round trip, then explicitly release approved formal records.
- Search real source chunks and released entities; browse catalogs, facts, experiments, analytics, recommendations, and reports.
- Run locally or with Docker Compose on a controlled single host.

## Product boundaries

| Area | Current behavior | Limit |
| --- | --- | --- |
| Document intake | Native-text PDF, DOCX, TXT, Markdown | Scanned or OCR-only files are not supported by the production workflow |
| Extraction | Evidence-anchored candidates and deterministic checks | No guarantee of complete quantitative coverage |
| Review | AI-delegated or human workbook review | AI review is not human approval |
| Retrieval | Hybrid search over source chunks and released records | Relevant results are not proof of scientific correctness |
| Modeling | Demo data and private datasets when supplied | Synthetic examples are not validated experimental evidence |
| Deployment | Local or Docker single-host operation | No built-in end-user login, RBAC, or tenant isolation |

## Architecture

```mermaid
flowchart LR
    U[Researcher] --> UI[Streamlit]
    U --> ADMIN[Admin console]
    UI --> API[FastAPI]
    ADMIN --> API
    API --> JOBS[Literature jobs]
    API --> DB[(SQLite)]
    API --> VECTOR[(ChromaDB)]
    API --> LLM[DeepSeek]
    JOBS --> VALIDATE[Python validation]
    VALIDATE --> REVIEW[AI or human review]
    REVIEW --> RELEASE[Explicit release]
    RELEASE --> DB
    RELEASE --> VECTOR
```

The backend owns persistence, validation, job orchestration, retrieval, and model routing. The Streamlit frontend calls the API and does not write directly to SQLite or ChromaDB.

## Literature workflow

1. Upload a document and create a job.
2. Parse native text into sections, tables, figures, and bounded context packs.
3. Extract candidate records from frozen local context using the configured DeepSeek route.
4. Validate structure, source locations, evidence, and relations.
5. Review the candidate package with AI delegation or a human workbook.
6. Explicitly release the approved formal subset to SQLite and ChromaDB.

| Stage | Purpose |
| --- | --- |
| Intake | Register the upload, metadata, and job |
| Stage 2 | Parse source text and locate evidence context |
| Stage 3A | Extract metadata and initial candidates |
| Stage 3B | Extract entities and relations |
| Stage 3C | Reconcile, normalize, and classify unresolved records |
| Stage 4A | Preflight and prepare review artifacts |
| Stage 4B | Apply AI-delegated or imported human decisions |
| Release | Publish approved formal records |

Jobs can be resumed from checkpoints. A failed, unresolved, or quarantined candidate is not silently promoted to formal data. Release is a separate action after review.

The backend administration console is at <http://127.0.0.1:8000/admin/literature/jobs>. It supports upload, job inspection, start/resume, and confirmed hard deletion. It is separate from the Streamlit product UI.

## Data authority

| Plane | Formal fact? | Purpose |
| --- | --- | --- |
| Released literature entities | Yes, within the configured evidence and review contract | Entity search, analytics, release-aware citations |
| Real full-text knowledge chunks | No | Source discovery and RAG context |
| Unresolved and quarantine sidecars | No | Repair and audit |
| Synthetic demonstration data | No | UI, modeling, and recommendation demos |
| Legacy literature projections | No, below the current entity contract | Compatibility and historical audit |
| Newly uploaded knowledge documents | No | RAG chunks only |
| Unreleased literature jobs | No | Staged extraction and review |

Real source text is not automatically a formal structured fact. Formal release requires evidence, schema, relation, and review gates. A released record still does not mean its scientific claim has been independently reproduced.

The production path does not infer values from missing table cells, failed OCR, or figures without usable evidence; promote background claims or recommendations as executed facts; merge identical text from different source locations; or mix demo records with released real-literature results. Empty, truncated, or schema-invalid model responses are not success-cache entries.

## Other workflows

- **Experiments:** Seed demo data or ingest a private dataset, then explore experiments, formulation/process records, measurements, and derived features.
- **RAG assistant:** Retrieve real full-text chunks, released formal entities, or both. Inspect cited source locations and release status before acting on an answer.
- **Analytics and recommendations:** Explore the formal data plane and generate hypotheses for follow-up experiments. Output quality depends on input coverage and review quality.
- **Reports and models:** Produce downstream summaries and model artifacts for decision support, subject to validation with an appropriate real dataset.

### Train on laboratory measurements

Start with the [dry-peel CSV template](data/demo/lab_training_template.csv). Enter one independent batch per row, give it a unique `experiment_id`, and use the same `formulation_family` for related batches or repeats that must stay together during evaluation. Record the substrate pair, the test protocol in `test_standard`, and the measured dry peel in N/15 mm. Use `replicate_count` for the number of measurements behind the batch result and `standard_deviation` for their spread in the same units. Leave unknown values empty.

For mixtures, put the ingredient list in one `components_json` cell and leave the legacy ingredient name and mass columns empty. In an Excel cell the following is valid JSON for the two diisocyanates in WPU6. Include the other reported ingredients when entering the whole formulation.

```json
[{"name":"IPDI","role":"diisocyanate","amount":7.81,"unit":"g"},{"name":"DDI","role":"diisocyanate","amount":23.43,"unit":"g"}]
```

Keep each ingredient's original unit. Supply `expanded_name` when the source defines an abbreviation, for example `三乙胺` for TEA in the DDI/IPDI paper. Use `mn_g_mol` for the reported polymer number-average molar mass and `supplier_grade` for the reported grade. The Experiment Explorer shows imported batches and their individual ingredients.

In a writable deployment, open **Data Ingestion**, preview the table, and confirm the import. In **Property Analytics → Imported experiments**, choose the target and model scope, then paste the measured batch IDs, one per line. For dry peel, select at least 20 labeled batches spanning at least three formulation groups, all measured using the same protocol on the same substrate pair. Choose **Pre-experiment** to evaluate predictions made before characterization. The optional holdout MAE limit uses the target's measurement unit.

The model card reports errors on held-out formulation groups, compares them with a median baseline, and lists the groups and experiment IDs used in each split. After evaluation the service refits the selected model on all selected batches. The Next Experiment Designer uses the synthetic demonstration models.

### Literature ML datasets

Offline scripts in `scripts/` turn a local literature snapshot into traceable, single-endpoint regression tables. Run them from the repository root:

```bash
python -m scripts.prepare_literature_ml      # outputs/全库文献处理 -> outputs/文献机器学习数据
python -m scripts.prepare_peel_expansion     # merge source-linked peel measurements
python -m scripts.prepare_peel_gap           # rebuild the reviewed peel set and external check
python -m scripts.evaluate_peel_expansion --data-dir <dir>
python -m scripts.build_pet_pe_predictor     # offline PET/PE peel predictor HTML
```

Each task CSV keeps `y`, `unit`, `x__*` feature columns, and document, sample, study, and protocol identifiers for lookup. T-peel and 180° peel are evaluated separately, holding out whole studies or formulations. Unreported amounts stay empty; only explicit zero amounts are encoded as 0. The inputs and generated tables under `outputs/` are local, source-derived artifacts and are not committed.

## Quick start

Requires Python 3.11 or newer. DeepSeek is not needed for browsing seeded demo data.

```bash
git clone https://github.com/Shengwei-Zhang/aquapu_copilot.git
cd aquapu_copilot
python3.11 -m venv .venv
source .venv/bin/activate
make install
cp .env.example .env
make demo-data
make seed
make ingest-docs
```

Run these in separate terminals:

```bash
make run-backend
make run-frontend
```

- Product UI: <http://127.0.0.1:8501>
- API docs: <http://127.0.0.1:8000/docs>
- Literature admin: <http://127.0.0.1:8000/admin/literature/jobs>
- Health: <http://127.0.0.1:8000/api/v1/health>
- Readiness: <http://127.0.0.1:8000/api/v1/ready>

For extraction, configure `DEEPSEEK_API_KEY` in your local `.env` or secret store and review the request budget before starting a job. `.env.example` defaults to `LLM_PROVIDER=deepseek`, `EMBEDDING_PROVIDER=local`, and `AQUAPU_ALLOW_REAL_API=true`. Successful calls are cached and usage is recorded. The local vector contract is 384 dimensions; changing embedding models requires re-indexing.

## Docker Compose

```bash
cp .env.example .env
docker compose config --quiet
docker compose up -d --build --wait --wait-timeout 300
```

The default bindings are `127.0.0.1:8000` and `127.0.0.1:8501`. Configure `BACKEND_BIND_HOST`, `BACKEND_PORT`, `FRONTEND_BIND_HOST`, or `FRONTEND_PORT` in `.env` as needed. Compose mounts `./data` for persistence and uses a model-cache volume.

```bash
make docker-admin-up  # backend and admin console only
make docker-up        # backend and frontend
make docker-logs
make docker-down
```

The backend health check uses `/api/v1/live`; the frontend uses `/_stcore/health`.

## Access modes

- **Private writable:** Keep `PUBLIC_DEMO=false`. Set `AQUAPU_API_TOKEN` and use the same bearer token for trusted API clients and the frontend. Put remotely accessible deployments behind appropriate network controls and TLS.
- **Public read-only demo:** Set `PUBLIC_DEMO=true` only with non-sensitive data. Do not expose private uploads, API keys, or review artifacts.

The service token is a deployment boundary, not an end-user identity system. The default SQLite and local Chroma setup is intended for a controlled single host.

## API

The running backend publishes request and response schemas at `/docs`. Key endpoints include:

- Health: `GET /api/v1/live`, `GET /api/v1/health`, `GET /api/v1/ready`.
- Jobs: `POST /api/v1/literature/jobs`, `GET /api/v1/literature/jobs`, `GET /api/v1/literature/jobs/{job_id}`, `DELETE /api/v1/literature/jobs/{job_id}`.
- Budget and execution: `GET /api/v1/literature/jobs/{job_id}/budget-estimate` (task-graph estimate), `POST /api/v1/literature/jobs/{job_id}/budget-estimate` (billed DeepSeek assessment; requires `confirm_real_api: true`), `POST /api/v1/literature/jobs/{job_id}/start`, `POST /api/v1/literature/jobs/{job_id}/resume`.
- Review and release: `GET /api/v1/literature/jobs/{job_id}/workbook`, `POST /api/v1/literature/jobs/{job_id}/review/preflight`, `POST /api/v1/literature/jobs/{job_id}/review/import`, `POST /api/v1/literature/jobs/{job_id}/review/ai-final`, `POST /api/v1/literature/jobs/{job_id}/release`.
- Released data: `GET /api/v1/literature/catalog`, `GET /api/v1/literature/facts`, `GET /api/v1/literature/analytics`, `GET /api/v1/literature/releases`.

Formal sample, hybrid search, experiment, document, assistant, model, recommendation, and report routes are also available. See `backend/api/routers/` and OpenAPI for their contracts.

## Validation and operations

```bash
make test
make lint
make route-validate
make evaluate
make pilot-quality-check
```

The `pilot-*` Make targets export, validate, sync, and apply literature review workbooks and reports. Tests that require private or generated pilot artifacts are marked. Real DeepSeek smoke tests are opt-in.

Runtime state defaults to `data/`: `aquapu.db`, `chroma/`, uploads, literature jobs and releases, checkpoints, review artifacts, caches, models, reports, and evaluation output. Back up SQLite, Chroma, and the literature artifact roots together. A database-only backup does not preserve source evidence and review history. Keep credentials out of the repository and backup bundles.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Production literature workflow](docs/PRODUCTION_LITERATURE_WORKFLOW.md)
- [Real literature pipeline](docs/REAL_LITERATURE_PIPELINE.md)
- [Human review workflow](docs/HUMAN_REVIEW_WORKFLOW.md)
- [DeepSeek extraction](docs/DEEPSEEK_LITERATURE_EXTRACTION.md)
- [Model routing](docs/DEEPSEEK_MODEL_ROUTING.md)
- [Data policy](docs/DATA_POLICY.md), [data card](docs/DATA_CARD.md), and [model card](docs/MODEL_CARD.md)
- [Responsible use](docs/RESPONSIBLE_USE.md)
- [Streamlit deployment](docs/STREAMLIT_DEPLOYMENT.md)
- [Evaluation](docs/EVALUATION.md) and [release checklist](docs/RELEASE_CHECKLIST.md)
- [Project specification](docs/PROJECT_SPEC.md) and [demo walkthrough](docs/DEMO_WALKTHROUGH.md)

Historical stage reports and archived specifications remain in `docs/` and `docs/archive/`. The root README describes the current product contract.

## Repository layout

```text
backend/     FastAPI routers, domain models, services, templates, CLI
frontend/    Streamlit UI and API client
config/      Model routing and application configuration
data/        Local runtime data, normally git-ignored
docs/        Architecture, policy, workflow, and operational documentation
scripts/     Demo generation, seeding, ingestion, evaluation, literature ML data preparation
tests/       Unit, API, and workflow tests
```
