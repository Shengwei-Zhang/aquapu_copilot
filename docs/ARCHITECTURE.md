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
