# AquaPU R&D Copilot Implementation Specification

## Source of truth

The repository-root `README.md` is the current product, data-authority,
operation, and deployment contract. This document records implementation
boundaries and milestone acceptance criteria. Historical product requirements
are retained under `docs/archive/` for lineage only.

## Current delivery: Milestones 1–8

The current release includes:

- a Python 3.11-compatible package and development tool configuration;
- environment-backed settings with no committed credentials;
- a FastAPI application with `GET /api/v1/health`;
- a Streamlit project entrypoint that communicates only through the API;
- JSON application logging and a custom exception hierarchy;
- provider-neutral LLM interfaces;
- deterministic mock, OpenAI, and Azure OpenAI provider skeletons;
- bounded DeepSeek literature metadata/experiment extraction with structured
  repair, evidence validation, content-addressed cache, usage accounting, and a
  human review queue for a pilot corpus only;
- local and Docker Compose execution;
- configuration, health endpoint, and mock-provider tests.
- normalized SQLite models for experiments, formulation components, process
  conditions, characterization results, and provenance;
- repository-backed experiment list and detail endpoints;
- a deterministic generator for 180 synthetic experiments with missing values,
  unit variations, outliers, failed examples, and potential duplicates;
- idempotent database seeding that preserves existing experiment IDs.
- UTF-8 CSV and XLSX experiment parsing with explicit source-column mapping;
- deterministic unit normalization with source and normalized values shown;
- configurable validation for identifiers, mass balance, NCO/OH, viscosity,
  solid content, substrates, component names, and duplicate IDs;
- non-persistent preview followed by separate explicit confirmation;
- uploaded-source retention and field-level provenance for committed rows;
- a Streamlit ingestion interface with mapping controls and validation reports.
- structured filters for formulation family, components, substrates, quality,
  NCO/OH ratio, solid content, and viscosity;
- experiment composition and peel-property charts with CSV export;
- interpretable similar-experiment retrieval using standardized formulation and
  process features plus explicit categorical match penalties.
- text-based PDF, DOCX, TXT, and Markdown parsing with reviewable chunks;
- persistent ChromaDB collections and deterministic offline lexical embeddings;
- transparent structured-data, literature, mixed-analysis, and out-of-scope
  query routing;
- extractive, citation-backed answers with source quotes and explicit
  insufficient-evidence rejection;
- eight synthetic knowledge documents and 25 RAG evaluation questions.
- target missingness, descriptive statistics, categorical group comparisons,
  and pairwise-complete Spearman association analysis;
- leakage-aware pre-experiment and post-characterization feature pipelines;
- deterministic comparison of a median baseline, ElasticNet, random forest,
  and extremely randomized trees using held-out and cross-validation metrics;
- persisted joblib artifacts and JSON/SQLite model cards containing feature
  ranges, diagnostics, feature importance, data versions, and limitations;
- a Property Analytics UI for actual-versus-predicted, residual, correlation,
  and contribution plots.
- deterministic bounded sampling around approved historical experiments;
- hard raw-material, formulation, process, solid-content, and crosslinker
  constraints with near-duplicate removal and diverse candidate selection;
- dry-peel, wet-peel, and viscosity predictions with model-derived uncertainty,
  nearest-experiment evidence, and standardized OOD penalties;
- three ranked experiment hypotheses with assumptions, risk flags, validation
  tests, model identifiers, and an explicit laboratory-verification warning;
- a Next Experiment Designer UI with approved-material and variable controls.
- immutable experiment comparison, optimization, failure analysis, and project
  progress reports with explicit source references and responsible-use labels;
- API-level RAG/router and recommendation-constraint evaluation datasets and
  scripts;
- GitHub Actions quality/container jobs, hardened non-root Docker services,
  architecture documentation, data/model cards, and a demo walkthrough.

OCR correction and unsupervised database release remain outside the implemented
MVP. New native-text sources can be processed through a unified, resumable
production job API and Streamlit page. Real provider execution remains
explicitly budgeted. Final review may be delegated to the evidence-bound AI
reviewer; this authority is audited as `ai_final_delegated`, never as human
approval, and unresolved rows remain excluded. `stage4b_ai` is an end-to-end
native-text target with a shared cumulative budget, atomic review checkpoints,
and a per-document run lock; it does not enable OCR or silent promotion.

The two-document literature pilot additionally uses one project-root
configuration source, one DeepSeek router, one evaluation snapshot, one human
review service, one workbook formatting layer, and an artifact manifest.
Operational CLI and read-only API adapters do not reimplement these rules.

## Milestone 9 status: Literature V2 parse foundation

Phase 0 and Phase 1A are implemented as an artifact-only foundation:

- validated `literature-v2.0` configuration and corpus-manifest contracts;
- stable content-hash IDs with duplicate and frozen-Gold exclusion checks;
- provider-neutral PDF, DOCX, TXT, Markdown, and unavailable-OCR adapters;
- page/block/table/cell artifacts with unambiguous page indexing and locators;
- deterministic text correction logs and page-level OCR requirement decisions;
- read-only manifest validation, dry-run inventory, and one-document parsing;
- isolated `corpus-v2` JSON/JSONL/report namespaces.

This status does not claim document profiling, section mapping, chunk
classification, sample/formulation/process/measurement extraction, provider
execution, review-workbook V2, database persistence, six-document Gold
evaluation, or full-corpus processing. The existing two-document Gold
compatibility implementation remains frozen.

## Milestone 10 status: Literature V2 Stage 2

Stage 1B evidence/versioning hardening and Stage 2 one-document semantic
profiling are implemented. Stage 2 integrates read-only structural preflight,
DeepSeek-routed document profiling and section mapping, deterministic
structure-aware chunking with physical table-cell provenance, routed table
semantics, mixed-section span splitting, recall-oriented chunk classification,
primary/secondary context-pack separation, dynamic routed-model context limits,
sanitized provider provenance, versioned artifacts, cache/checkpoint resume,
and explicit real-API budgets.

Stage 2 does not extract or persist formulations, procedures, measurements, or
experiment entities. It does not resolve sample relations, calculate chemistry,
write review workbooks or databases, or process the full corpus.

## Milestone 11 status: unified production literature workspace

The production-facing orchestration layer is implemented without creating a
parallel extractor:

- content-addressed upload registration for PDF/DOCX/TXT/Markdown;
- explicit source-rights confirmation and frozen-Gold exclusion;
- local parse/OCR preflight with OCR disabled;
- persistent append-only-style JSON job state and atomic updates;
- one process-wide execution queue and per-stage checkpoint/resume;
- composition of the existing Stage 2, 3A, 3B, deterministic Stage 3C, and
  Stage 4A services;
- one cumulative fail-closed provider budget shared by all semantic stages;
- atomic raw final-response capture before business validation;
- optional automatic ChromaDB indexing for evidence-grounded RAG;
- APIs and Streamlit controls for upload, explicit start, monitoring, workbook
  download, formal-entity search, and aggregate analytics;
- read-only discovery of active Stage 3C revisions, excluding stale revision
  roots from the formal catalog.

The workspace deliberately does not auto-accept unresolved/quarantined facts,
does not perform OCR, and does not release reviewed data to the experiment
database without a separate human decision.

## Acceptance criteria

- The default `LLM_PROVIDER=mock` configuration starts without credentials.
- Configuration is validated by Pydantic Settings.
- The health endpoint returns an explicit Pydantic response schema.
- The frontend does not access a database directly.
- Synthetic records are explicitly labeled and reproducible from a fixed seed.
- Re-running the seed command does not overwrite existing records.
- Experiment API requests use explicit Pydantic response schemas.
- Preview requests do not write records.
- Imports containing validation errors are blocked as a whole.
- Existing experiment IDs are reported and never overwritten.
- Similarity results exclude the query experiment and disclose their feature
  overlap, category matches, and distance.
- Uploaded document text is treated only as untrusted evidence, not executable
  instructions.
- Document preview does not write files, database rows, or vectors.
- Every returned document claim includes a source identifier and quote.
- Model target columns are excluded from every feature pipeline.
- An explicit warning is shown when advanced models do not beat the median
  baseline in cross-validation.
- Model cards identify the data version, feature scope, missing-value strategy,
  diagnostics, and synthetic-data limitation.
- Recommendation candidates use only approved material categories and remain
  inside submitted and hard operational bounds.
- Every recommendation exposes uncertainty, OOD score, nearest structured
  experiments, model IDs, assumptions, risk flags, and validation tests.
- Reports distinguish observations, model evidence, and generated hypotheses,
  persist immutable Markdown, and repeat source and responsible-use boundaries.
- Tests and Ruff checks pass.
- Real API keys, model names, and machine-specific paths are not hardcoded.

## Responsible-use boundary

All future model outputs and recommendations must remain traceable, bounded,
clearly labeled as unvalidated hypotheses, and subject to qualified chemist and
laboratory review.
