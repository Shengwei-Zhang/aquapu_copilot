# AquaPU R&D Copilot Architecture

This document describes the release-candidate architecture. It is a local
demonstration design, not a claim of production deployment.

## Runtime

```text
Streamlit UI
    |
    | REST /api/v1
    v
FastAPI
    |-- experiment ingestion, exploration, similarity
    |-- document parsing, ChromaDB retrieval, routed RAG
    |-- property analytics and scikit-learn models
    |-- bounded recommendation and OOD scoring
    `-- deterministic Markdown reports
          |                 |
          v                 v
       SQLite            filesystem
   structured records   uploads/models/reports
          |
          v
       ChromaDB
   document chunks only
```

The frontend never accesses persistence directly. API requests and responses use
explicit Pydantic schemas. Repositories isolate SQLite operations; services own
business logic; routers translate transport errors.

### Service and artifact organization

- `backend/services/literature/stage*_pipeline.py` contains the reusable active
  Stage 2--4 pipeline boundaries.
- `backend/services/literature/release.py` and the review services form the
  active publish/review path. They must not depend on document-specific replay
  modules.
- `backend/services/artifact_io.py` owns deterministic JSON/JSONL rendering,
  SHA-256 file identity, and atomic artifact replacement. Active pipeline code
  must use this contract instead of defining local serialization helpers.
- Document-, wave-, and revision-named modules under
  `backend/services/literature/` are frozen execution lineage. They remain
  importable for audit and deterministic replay, but are not a second runtime
  architecture and should not receive new shared infrastructure logic.

This boundary deliberately separates reusable product code from append-only
scientific lineage. Removing historical modules merely because they resemble
one another would break provenance; shared behavior should instead move into a
small reusable service and the lineage modules can migrate only when replay
hashes are explicitly verified.

On Streamlit Community Cloud, `frontend/runtime.py` starts the same FastAPI
application on loopback and the existing typed HTTP client calls it locally.
This preserves the API boundary while exposing only one Streamlit URL.

## Model boundaries

- DeepSeek is used for grounded answer synthesis and schema-based report
  extraction. It receives only the user question/report text and bounded source
  evidence needed for that operation.
- Document embeddings are generated locally with ONNX MiniLM; source text is not
  sent to a separate embedding API.
- Generated source identifiers are checked against the retrieved citation
  whitelist. Invalid model output falls back to an extractive answer.
- Public mode blocks shared experiment, document, extracted-report, and model
  persistence. Generated reports are returned without entering shared inventory.

## Traceability boundaries

- Structured observations retain experiment IDs and provenance.
- Document claims include source IDs, quotes, and retrieval scores.
- Predictions include model IDs, metrics, data versions, and uncertainty.
- Recommendations include approved constraints, OOD scores, nearest experiments,
  assumptions, risk flags, and validation tests.
- Reports label observations, model evidence, hypotheses, and source references.

## Local persistence

- `data/aquapu.db`: SQLite structured data and inventories.
- `data/chroma/`: document vectors.
- `data/uploads/`: retained source uploads.
- `data/models/`: joblib artifacts and JSON model cards.
- `data/reports/`: immutable Markdown reports.

These paths are configurable through environment variables.

## Pilot literature operations

Pilot literature artifacts remain outside SQLite until explicit review. The
operational flow is:

```text
final_package_v311.json
    |-- PilotReportingService -> EvaluationSnapshot -> JSON/Markdown/CSV
    |-- HumanReviewService -> WorkbookExporter -> review template
    `-- PilotOperationsService -> read-only FastAPI status endpoints

deepseek_routing.yaml -> DeepSeekRouter
    |-- RoutedExecutor
    `-- RouteValidationService (dry-run, no provider call)
```

`Settings` and `PathResolver` resolve every artifact from the project root.
`artifact_manifest.json` identifies current files. Excel formulas mirror Python
approval rules; a mismatch blocks review apply and `eda_ready`. Compatibility
scripts contain argument parsing only and delegate to project services.

## Non-Pilot single-document operations

`literature process-one` is a separate orchestration boundary; it does not
remove or bypass the two-document Pilot whitelist:

```text
Batch manifest + one document ID
  -> SingleDocumentPipelineService
     -> Phase 1 PDF/page/table services
     -> Phase 2 bounded candidate and evidence extraction
     -> DeepSeekRouter / RoutedExecutor
     -> unified DocumentPackage and deterministic validation
     -> audit_v311 evidence packets
     -> WorkbookExporter and document report
     -> scoped Artifact Manifest
```

The stable stage list is recorded in `run_state.json`. Each completed stage has
input and output checksums; resume skips only matching checkpoints, while an
input change or `--force-stage` invalidates the necessary downstream stages.
`run.lock` prevents concurrent processing of the same document and safely
recovers abandoned locks.

Dry-run reads only manifest and existing planning metadata. Mock mode may parse
the local PDF but uses structured mock responses and an isolated cache. Real
mode is fail-closed behind CLI authorization, an environment opt-in, API key,
and hard call/token budgets. Mock and non-Gold results remain excluded from
analysis, modeling, and release.
