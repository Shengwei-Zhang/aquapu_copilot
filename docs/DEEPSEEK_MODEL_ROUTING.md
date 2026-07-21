# DeepSeek Scenario-Based Model Router

The literature pipeline routes each bounded text task by complexity, evidence
risk, and cross-page/cross-table requirements. It does not send complete PDFs
to a model and does not route every task to the most expensive tier.

## Routing tiers

- **Python deterministic**: hashes, IDs, DOI regex candidates, page and quote
  validation, exact sample-code linking, units, numeric ranges, foreign keys,
  table shape checks, bilingual figure-number deduplication, duplicate
  table/figure measurements, cache keys, and atomic writes.
- **Flash, thinking disabled**: metadata, document/section/figure/table
  classification, one clear table, explicit material roles and names, simple
  measurements, and JSON repair.
- **Flash, thinking high**: explicitly moderate, low-risk semantic decisions
  such as a small ambiguity or two adjacent tables.
- **Pro, thinking high**: experiment-series and complex sample definition,
  procedures, scoped test methods, cross-page/cross-table linking, conflicting
  material roles, validation-failure review, and evidence audit.
- **Pro, thinking max**: procedure branch reconstruction, critical conflicts,
  final machine audit, and combined cross-page/cross-table conflicts.

Language alone never upgrades or downgrades a route.

## Frozen pilot baseline (`ds-routing-v1.1`)

The v3.1.1 pilot freezes table semantic and material-role classification on
Flash without thinking, experiment-series definition on Pro high, and
procedure-branch reconstruction plus final rollup audit on Pro max. A
controlled A/B test may override one procedure call to Pro high; this is
recorded with `route_override` and `override_reason` and does not change the
default policy.

API transport, response parsing, local schema contracts, evidence
sufficiency, evidence support, audit verdict, deterministic Gold, and human
review are separate statuses. In particular, a successful API response with
insufficient evidence maps to `unable_to_verify`, not provider failure.

## Visual inputs

`requires_visual_input=true` returns `vision_preprocessing_required`. The caller
must first render the PDF page and use OCR, table parsing, figure cropping,
flow-node transcription, or human visual review. Only resulting text or
structured records may enter the DeepSeek router. An image path is not treated
as image understanding.

## Policy and environment

The versioned policy is `config/deepseek_routing.yaml`. Model names come from
`DEEPSEEK_FLASH_MODEL` and `DEEPSEEK_PRO_MODEL`; API credentials remain in the
environment. Route defaults can be changed in YAML. Environment settings can
override model names, timeouts, retries, concurrency, fallback policy, cache,
and usage-report paths.

Legacy model names `deepseek-chat` and `deepseek-reasoner` are rejected.
Fallback is disabled by default. A provider failure is never converted into
`not_found` and never replaced with mock output.

## Context protection

Internal soft limits are 16k tokens for Flash non-thinking, 24k for Flash
thinking, 40k for Pro high, and 60k for Pro max. An oversized request returns
`context_split_required` before any API call. Split on complete sections,
tables, experiment series, or procedure steps, retain adjacent context, run
local extraction first, and use a bounded Pro summary only when cross-block
merging is necessary.

## Inspect and test

Show every default route without an API call:

```bash
python scripts/show_deepseek_routes.py
```

Inspect a scenario:

```bash
python scripts/show_deepseek_routes.py \
  --task cross_table_linking --risk high \
  --cross-page --cross-table --ambiguous
```

Run the pilot dry-run:

```bash
python scripts/deepseek_routing_smoke_test.py --dry-run
```

Real smoke tests require all three: `DEEPSEEK_ENABLE_REAL_API_TESTS=true`, a
valid `DEEPSEEK_API_KEY`, and `--real`.

## Cache, usage, and failures

Cache identity includes task, document, content hash, prompt/schema/policy
versions, model, thinking mode, and reasoning effort. Invalid JSON, failed
Pydantic validation, and API failures are never written as successful cache.

Non-sensitive usage rows are written to
`data/evaluation/deepseek_routing_usage.csv`. They contain route, token,
latency, retry, cache, fallback, and error metadata—not API keys, source
documents, full prompts, or reasoning content. Aggregates are written to
`deepseek_routing_report.json` and `.md`.

JSON failures receive one local deterministic repair attempt and at most one
Flash non-thinking JSON-repair request. Read/connect/protocol/provider errors
remain explicit after bounded retries. Context should be reduced before a
further attempt; identical requests are not retried indefinitely.
