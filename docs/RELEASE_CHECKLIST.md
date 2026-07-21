# MVP Release Checklist

## Automated acceptance evidence

- `pytest`: 36 tests passed.
- `ruff check .`: passed.
- `mypy backend`: passed with strict configuration.
- `python scripts/evaluate_system.py`: 25/25 RAG/router cases, 3/3
  recommendation-constraint cases, and 20/20 report-extraction fields passed.
- `python scripts/validate_source_manifest.py --public`: source license, path,
  checksum, and redistribution checks passed.
- Single-process runtime smoke test: loopback FastAPI started successfully from
  the Streamlit bootstrap, including cold-start seed, document indexing, and
  three baseline models.
- `docker compose build`: backend and frontend images built on Linux arm64 with
  Python 3.11.
- Container health checks: backend and frontend returned HTTP 200 and reached
  `healthy`.

## Delivered artifacts

- FastAPI API and Swagger UI at `/docs`.
- Streamlit workflows for ingestion, exploration, RAG, analytics,
  recommendations, and reports.
- DeepSeek chat/structured generation integration with retry, local ONNX
  embeddings, citation whitelisting, and extractive fallback.
- Review-first lab-report extraction with field-level source quotes and
  provenance.
- Streamlit Community Cloud configuration, read-only public mode, and
  reproducible source manifest tooling.
- SQLite, ChromaDB, retained uploads, joblib model artifacts, JSON model cards,
  and Markdown reports.
- GitHub Actions quality and container-build jobs.
- Architecture, data card, model card, responsible-use guidance, screenshot
  guide, and demo walkthrough.
- Synthetic demo experiments, knowledge documents, mock lab reports, RAG cases,
  extraction gold records, and recommendation cases.

## Manual release steps

1. Record the 3–5 minute walkthrough in `docs/DEMO_WALKTHROUGH.md`.
2. Capture the views listed in `docs/screenshots/README.md`.
3. Review screenshots and recording for credentials or machine-specific paths.
4. Create a Git repository/commit and publish only after owner review.
5. Configure branch protection and required GitHub Actions checks.
6. Add a licensed real dataset and open literature to `data/source_manifest.json`.
7. Configure `DEEPSEEK_API_KEY` in Streamlit Secrets and deploy `frontend/app.py`.
8. Verify the public URL and record it in the application materials.

The MVP software acceptance checklist is complete. Demo recording and repository
publication, real-data onboarding, Streamlit account authorization, and the
public URL remain owner-controlled manual actions.
