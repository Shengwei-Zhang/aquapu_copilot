# Streamlit Community Cloud deployment

## Product mode

The public deployment runs Streamlit and a loopback-only FastAPI server in one
process. SQLite, Chroma, model artifacts, and reports are rebuilt under `/tmp`
after a cold start. The public API blocks experiment, document, extracted-report,
and model persistence. Generated reports are returned to the requesting browser
without being added to the shared report inventory.

## Deploy

1. Push the reviewed repository to GitHub.
2. Create a Streamlit Community Cloud app with `frontend/app.py` as its entrypoint.
3. Copy `.streamlit/secrets.example.toml` into the app's Secrets editor.
4. Replace `DEEPSEEK_API_KEY` with a valid key. Never commit `secrets.toml`.
5. Deploy and wait for the first-run database, document index, and three baseline
   models to be created.
6. Verify the Overview, Experiment Explorer, R&D Assistant, Next Experiment
   Designer, report download, and read-only upload behavior.

## Data onboarding

Only package content whose license allows public redistribution. Add each file to
`data/source_manifest.json` with its original URL or DOI, license, SHA-256,
download date, and field mapping. Validate and ingest it locally with:

```bash
python scripts/ingest_source_manifest.py --public
```

The bundled manifest currently contains only the deterministic synthetic fallback.
Do not describe model metrics as real-world validation until a licensed real
dataset has been supplied, mapped, reviewed, and documented.

## DeepSeek and embeddings

DeepSeek supplies text generation and structured extraction through its
OpenAI-compatible chat API. Source text is embedded locally with Chroma's ONNX
MiniLM model because DeepSeek does not provide an embeddings endpoint. If
DeepSeek is unavailable, retrieval and browsing remain available and RAG falls
back to a citation-preserving extractive response.

## Persistence limitation

Streamlit Community Cloud's local filesystem is ephemeral and its process can
sleep or restart. This setup is appropriate for a public portfolio and controlled
evaluation, not an enterprise multi-user deployment. A private deployment should
use authenticated access, PostgreSQL, object storage, managed secrets, backups,
and audit logs.
