# Local deployment acceptance — 2026-08-15

## Outcome

The private local application runtime is accepted for controlled literature
search, analysis, and evidence-bound retrieval. This is not a public,
multi-user, safety, regulatory, or autonomous formulation release.

## Accepted runtime

- FastAPI production-mode process: HTTP 200.
- SQLite readiness: valid.
- Chroma formal-index readiness: valid.
- Streamlit health and root page: HTTP 200.
- Swagger and OpenAPI: HTTP 200.
- Active reviewed releases: 25.
- Formal vectors: 469.
- Real full-text vectors: 590 chunks from 25 released sources.
- Review authority: 6 `human_roundtrip`, 19 `ai_final_delegated`.
- Hybrid search: available.
- Provider/mock/fallback/OCR calls added during deployment acceptance: 0/0/0/0.

The six pre-scale R2 documents added 40 formal entities: 4 Samples, 22
FormulationFacts, and 14 TestMethods. They added no formal Measurement or
DerivedFeature. Their unresolved/quarantined sidecars were not published.

## Deployment corrections

1. Docker Compose now uses `EMBEDDING_PROVIDER=local` by default. This matches
   the 384-dimensional MiniLM embeddings used by the persisted Chroma index;
   the prior 1024-dimensional mock default could make vector search unavailable.
2. `/api/v1/ready` now verifies that SQLite and the formal Chroma collection
   are accessible.
3. The backend container health check uses `/api/v1/ready` rather than process
   liveness alone.
4. Backend and frontend images include the routing and Literature V2 config
   files required by production workflows.

## Remaining external deployment item

`docker compose config` is valid. Image build and container health validation
could not run because Docker Desktop was manually paused and its CLI restart did
not unpause the engine. This does not affect the accepted native local runtime.
After unpausing Docker Desktop in its dashboard, run:

```bash
docker compose build
docker compose up -d
docker compose ps
curl --fail http://localhost:8000/api/v1/ready
curl --fail http://localhost:8501/_stcore/health
```

## Product boundary

The application is ready for controlled local use of formal released entities.
It is not ready for unattended quantitative extraction across all document
types: the most recent six documents contributed zero formal Measurements, and
ambiguous or cell-unproven numeric records remain unresolved.

## Pre-release hardening addendum

The append-only pre-release hardening revision superseded the active release
projection without changing upstream reviewed packages. It removed 15
assessment-only `not_computable` DerivedFeatures and two empty EvidenceAnchors
from the formal plane, normalized formal release states, indexed every released
native source for full-text RAG, and made the formal release view the Streamlit
default. See [Pre-release hardening](PRE_RELEASE_HARDENING_2026-08-15.md).

Docker now defaults to read-only public-demo mode. Writable production mode
requires `PUBLIC_DEMO=false` and `AQUAPU_API_TOKEN`; otherwise the write gate or
readiness check fails closed.
