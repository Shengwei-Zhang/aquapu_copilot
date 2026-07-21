# AquaPU Copilot

AquaPU Copilot is a research-support application for traceable waterborne
polyurethane adhesive formulation and experimental-data workflows.

> The project implements Milestones 1–8 (foundation, structured
> synthetic experiment data, review-first ingestion, and experiment
> exploration, evidence-grounded document retrieval, and reproducible baseline
> property modeling with bounded next-experiment hypotheses and traceable
> Markdown reports). It uses
> synthetic demonstration data only and does not provide validated industrial,
> safety, regulatory, or production recommendations.

The complete product requirements and milestone plan are in
[`AquaPU_Copilot_README.md`](AquaPU_Copilot_README.md). The implementation
contract is summarized in [`PROJECT_SPEC.md`](PROJECT_SPEC.md).

## Capabilities

The interview-oriented capability and architecture map is maintained in
[`INTERVIEW_RELEASE_CHECKLIST.md`](INTERVIEW_RELEASE_CHECKLIST.md). It maps the
implementation to five end-to-end flows: literature ingestion, grounded Q&A,
structured analysis, property modeling, and constrained experiment
recommendation.

- Review-first CSV/XLSX ingestion with mapping, normalization, validation, and
  provenance.
- Structured experiment filters, charts, export, and interpretable similarity.
- Offline document ingestion and citation-backed routed RAG.
- DeepSeek-backed grounded synthesis with a server-side citation whitelist and
  local semantic embeddings.
- Review-first PDF/DOCX laboratory-report field extraction with exact source
  quotes and human confirmation.
- Pilot-only real-literature metadata and experiment extraction with bounded
  DeepSeek contexts, field-level evidence validation, cache/resume, and an
  approved-only review queue. This does not mean the full corpus is processed.
- Missingness, descriptive statistics, group analysis, and Spearman association.
- Leakage-aware model comparison, diagnostics, artifacts, and model cards.
- Constrained candidate generation with uncertainty, OOD, and nearest evidence.
- Four deterministic Markdown report types with source references and download.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for system boundaries.

## Local setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env
python scripts/generate_demo_data.py
python scripts/seed_database.py
python scripts/ingest_demo_documents.py
```

Run the backend:

```bash
uvicorn backend.main:app --reload --port 8000
```

Run the frontend in another terminal:

```bash
streamlit run frontend/app.py --server.port 8501
```

The API health endpoint is available at
`http://localhost:8000/api/v1/health`, and interactive API documentation is at
`http://localhost:8000/docs`.

Milestone 2 experiment endpoints:

- `GET /api/v1/experiments`
- `GET /api/v1/experiments/{experiment_id}`

Milestone 3 ingestion endpoints:

- `POST /api/v1/experiments/import/preview`
- `POST /api/v1/experiments/import`

Use `data/demo/import_example.csv` to exercise mapping, unit normalization,
validation, and explicit confirmation from the Streamlit Data Ingestion tab.

Milestone 4 exploration endpoints:

- `GET /api/v1/experiments/options`
- `GET /api/v1/experiments/{experiment_id}/similar`

The Streamlit Experiment Explorer provides categorical and numeric filters,
experiment detail charts, structured records, nearest experiments, and CSV
export.

Milestone 5 knowledge and assistant endpoints:

- `POST /api/v1/documents/preview`
- `POST /api/v1/documents/ingest`
- `GET /api/v1/documents`
- `POST /api/v1/assistant/query`

The default mock provider performs deterministic lexical embedding with no
network access. Answers distinguish experiment observations from document
claims, include source quotes, reject insufficient evidence, and treat uploaded
content as untrusted data.

Milestone 6 analytics and model endpoints:

- `GET /api/v1/analytics/properties/{target}`
- `POST /api/v1/models/train`
- `GET /api/v1/models`
- `GET /api/v1/models/{model_id}`
- `GET /api/v1/models/{model_id}/metrics`

The Property Analytics tab reports missingness, descriptive statistics,
group comparisons, and pairwise-complete Spearman associations. Training
compares a median baseline, ElasticNet, random forest, and extremely randomized
trees using a held-out set and deterministic five-fold cross-validation.
Pre-experiment and post-characterization feature scopes are separated to avoid
target leakage. Persisted model cards include diagnostics, feature importance,
training ranges, data version, and explicit synthetic-data limitations.

Milestone 7 recommendation endpoint:

- `POST /api/v1/recommendations/generate`

The Next Experiment Designer samples 1,000 candidates around approved
historical experiments, enforces raw-material and process bounds, ranks
predicted dry peel, wet peel, and viscosity, penalizes uncertainty and OOD
distance, removes near duplicates, and returns three diverse candidates. Every
candidate includes nearest experiments, model IDs, assumptions, risk flags,
recommended validation tests, and an explicit unvalidated-hypothesis warning.

Milestone 8 report endpoints:

- `POST /api/v1/reports/generate`
- `GET /api/v1/reports`
- `GET /api/v1/reports/{report_id}`

The Report Center creates experiment comparison, formulation optimization,
failure analysis, and project progress reports. Reports distinguish observations,
model evidence, and hypotheses, and can be downloaded as Markdown.

## Evaluation

With the backend running and demo documents indexed:

```bash
make evaluate
```

This evaluates 25 routing/RAG cases and three recommendation-constraint cases,
then writes `data/evaluation/evaluation_report.md`. It checks software behavior
and traceability, not scientific validity.

## Quality checks

```bash
pytest
ruff check .
mypy backend
```

Docker users can start both services with:

```bash
docker compose up --build
```

For a single-URL public deployment, follow
[the Streamlit Community Cloud guide](docs/STREAMLIT_DEPLOYMENT.md). The public
mode is intentionally read-only and rebuilds its approved data and models after
cold starts.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Synthetic data card](docs/DATA_CARD.md)
- [Exploratory model card](docs/MODEL_CARD.md)
- [Responsible use](docs/RESPONSIBLE_USE.md)
- [3–5 minute demo walkthrough](docs/DEMO_WALKTHROUGH.md)
- [Screenshot guide](docs/screenshots/README.md)
- [MVP release checklist](docs/RELEASE_CHECKLIST.md)
- [Streamlit deployment](docs/STREAMLIT_DEPLOYMENT.md)
- [Real literature corpus pipeline](docs/REAL_LITERATURE_PIPELINE.md)
- [DeepSeek literature extraction and review](docs/DEEPSEEK_LITERATURE_EXTRACTION.md)
- [DeepSeek scenario-based model routing](docs/DEEPSEEK_MODEL_ROUTING.md)

## DeepSeek model routing

Literature extraction uses a versioned scenario router rather than one model
for every task. Configure `DEEPSEEK_FLASH_MODEL=deepseek-v4-flash`,
`DEEPSEEK_PRO_MODEL=deepseek-v4-pro`, and
`DEEPSEEK_ROUTING_CONFIG=config/deepseek_routing.yaml`. Deterministic and visual
preprocessing routes do not call DeepSeek. Flash handles bounded simple tasks;
Pro is reserved for complex or critical reasoning. Legacy model names are
rejected, fallback is disabled by default, and real smoke tests are explicitly
opt-in.

Use `python scripts/show_deepseek_routes.py` to inspect decisions and
`python scripts/deepseek_routing_smoke_test.py --dry-run` to verify the two
pilot scenarios without an API call.

## Pilot Literature Extraction Status

The operational pilot contains exactly two Gold cases. Its current machine
state is:

- Gold assertions: `179/179`
- `pilot_machine_ready = true`
- `pilot_human_approved = false`
- `data_release_status = excluded_pending_human_review`

When local pilot assets are present, current artifacts are resolved from
`data/evaluation/artifact_manifest.json`; filenames containing `improved` or
`final` are not treated as authoritative.

The public Git release is intentionally source-only. Real PDFs, extracted
intermediate packages, review workbooks, caches, generated models, databases,
and evaluation outputs remain local and are excluded by `.gitignore`. The
repository retains synthetic demo data and compact Gold fixtures so the product
architecture can be reviewed without redistributing source literature.

## DeepSeek Routing

All production and dry-run decisions use the policy-backed
`backend.llm.routing.router.DeepSeekRouter`. Flash handles bounded
classification and normalization. Pro high is the default for Procedure Branch
reconstruction and other complex evidence tasks. Procedure Branch escalates to
Pro max only when its complexity score reaches 5, risk is critical, evidence
conflicts, validation fails, output remains ambiguous, or max is explicitly
requested. Deterministic validation does not call DeepSeek.

Run a safe dry-run through the production router:

```bash
python -m backend.cli llm route validate
```

This command never calls the provider. Real API validation remains a separate,
explicitly enabled operation and is not part of CI or `pilot-quality-check`.

## Human Review Workflow

```bash
python -m backend.cli literature report
python -m backend.cli literature review export
python -m backend.cli literature review validate
```

The reviewer then reviews the 42 P0 table, Procedure Branch, and Test Method
units, closes blocking exceptions, and approves both documents with reviewer
and timestamp fields. Measurements remain traceable but normally inherit their
Table decision; exception Measurements require direct review.

After copying the template to
`data/review/pilot_human_review_in_progress.xlsx`, synchronize and validate
before applying:

```bash
python -m backend.cli literature review sync
python -m backend.cli literature review validate \
  --workbook data/review/pilot_human_review_in_progress.xlsx
python -m backend.cli literature review apply
```

Apply refuses an Excel/Python approval-gate mismatch and writes a new approved
workbook instead of overwriting the extraction source.

Read-only backend status endpoints:

- `GET /api/v1/literature/pilot/status`
- `GET /api/v1/literature/documents/{document_id}/review-summary`
- `GET /api/v1/literature/review/queue`
- `GET /api/v1/llm/routing/policy`

## Safety Boundaries

- Model output cannot directly write the formal database.
- Numeric values are checked by deterministic Python validation.
- Insufficient evidence returns `unable_to_verify`.
- Data cannot become `eda_ready` before explicit human approval.
- `modeling_ready` requires a separate formulation, comparability, unit,
  replication, independence, bias, and leakage assessment.
- Pilot commands do not process non-pilot documents.

Equivalent Make targets are `pilot-report`, `pilot-review-export`,
`pilot-review-validate`, `pilot-review-sync`, `pilot-review-apply`,
`route-validate`, and `pilot-quality-check`.

## Limitations

The formal experiment data and indexed demo knowledge are synthetic. Real PDF
literature may be processed only into an isolated, unapproved review queue.
Models are small-sample
exploratory baselines; uncertainty and OOD scores are not calibrated
probabilities. The application has no ELN/LIMS integration, scanned-document
OCR, enterprise authentication, safety approval, or industrial validation.
Every recommendation requires qualified review and controlled laboratory tests.
