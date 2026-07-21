# Evaluation

Evaluation covers software behavior, evidence traceability, routing policy,
schema contracts, human-review gates, and deterministic Gold assertions. It
does not establish scientific validity or production readiness.

## Release-candidate snapshot

- Gold assertions: `179/179`
- Local RC tests: `249 passed`
- Optional real-provider smoke test: `1 skipped`
- Routing policy: `ds-routing-v1.2`
- Pilot machine ready: `true`
- Pilot human approved: `false`
- Release status: `ready_for_human_review`
- Data release status: `excluded_pending_human_review`

The public source-only checkout skips tests explicitly marked `pilot_assets`
when non-public local pilot artifacts are unavailable.

## Test layers

- **Unit tests**: schemas, normalization, routing, evidence rules, Gold values,
  approval gates, provenance, and deterministic business logic.
- **Integration tests**: APIs, mock-provider execution, review roundtrip,
  artifact reporting, and dry-run routing.
- **Single-document tests**: stage order, no-provider dry run, real-API gate,
  run locks, checkpoint invalidation, resume idempotency, single-row manifest
  updates, quality gates, Pilot checksum protection, and mock ineligibility.
- **Optional provider smoke test**: real DeepSeek connectivity; disabled by
  default and excluded from CI.

## Commands

```bash
pytest -m "not deepseek_smoke"
ruff check .
mypy backend scripts
python scripts/validate_source_manifest.py --public
```

Single non-Pilot document planning and orchestration:

```bash
python -m backend.cli literature process-one \
  --document-id LIT-1424950D5CED \
  --mode dry-run \
  --json-output
python -m backend.cli literature process-one \
  --document-id LIT-1424950D5CED \
  --mode mock \
  --resume
```

Both modes must report zero real API calls. Mock quality-gate results validate
the pipeline wiring only and cannot establish scientific validity or data
release eligibility. A non-Gold document always uses
`gold_status=not_available`.

With local pilot assets:

```bash
make pilot-quality-check
```

## Gold boundary

Gold files are compact assertions for the two pilot documents. They are not
full-text publications. Passing Gold checks verifies expected extracted values
and links; it does not replace human review.

## Interpretation

`pilot_machine_ready=true` means configured machine checks passed for the local
pilot snapshot. It does not mean:

- the full corpus was processed;
- every record was manually approved;
- the data is fit for production decisions;
- baseline models are scientifically validated; or
- the dataset has reached `modeling_ready`.
