# Literature V2 Stage 2 Remediation Report

Desensitized report for the Stage 2 remediation pilot on
`LIT-1424950D5CED`. No paper full text, provider payloads, private
manifests, cache bodies, or generated cell contents are included.

## Scope

- Stay on Stage 2 only (no Stage 3).
- Dynamic token soft/hard policy (`ds-routing-v1.3`).
- Table candidate recovery + DeepSeek table semantics.
- Mixed Conclusion/References handling and secondary routing.
- Context-pack canonical identity / corrupt checks.
- DeepSeek provider provenance.
- Offline verification, one real pilot under budget, explicit `--resume`.

## Offline verification

| Check | Result |
|---|---|
| `pytest -m "not deepseek_smoke"` | 333 passed, 1 deselected |
| `ruff check .` | passed |
| `mypy backend scripts` | passed |
| `python -m backend.cli llm route validate` | regenerated `deepseek_route_validation_v1_3.*` |
| `python -m backend.cli artifacts validate` | 0 failing rows |

Contract recovery note: an earlier broad reverse-apply had removed Stage 1B
symbols (`CanonicalEvidenceLocator`, `validate_evidence_anchor`, Stage 2
manifest hooks). Those were restored from the conversation patch history and
re-validated by Stage 1A/1B unit tests before the real pilot.

## Real pilot budget

Document: `LIT-1424950D5CED`
Mode: `real`
Limits: 16 billable calls / 100k input / 40k output

| Run | Outcome | Billable | Cache hits | Notes |
|---|---|---:|---:|---|
| 1 | `failed` | 7 | 0 | Hard-failed on invented sample names during chunk classification |
| 2 | `classified` | 3 | 6 | After sanitizing invented names to warnings; reused cached profile/section/table calls |
| 3 `--resume` | `classified`, `resumed=true` | 0 new | n/a | Finished in ~2s; loaded completed Stage 2 artifacts |

Cumulative unique billable calls for remediation path: **10 / 16**.
Database writes: **0**.

## Semantic spot check

### Versions

- `schema_version=literature-stage2-v1.1`
- `artifact_version=corpus-v2-stage2-v1.1`
- `routing_policy_version=ds-routing-v1.3`
- Stage 2 artifact set validation: `valid`

### Tables

| Observation | Evidence |
|---|---|
| Recipe/performance tables recovered | 2 `data_table` candidates via `caption_bounded_text_geometry`; page indexes 2 and 4; 43 and 24 physical cells; captions present; recovery `resolved` |
| Figure-axis false tables demoted | 5 `figure_axis` candidates (`pymupdf_find_tables`) with purposes `unrelated` |
| Downstream exclusion | 0 chunks reference figure-axis table IDs; only the 2 data tables appear in pack `table_context_ids` |

### Sections / secondary

- Conclusion and references appear as separate roles:
  `conclusion_secondary_summary` and `reference`.
- Chunk classifications include `secondary_summary` / `reference`.
- `secondary_mention=true` on 6 classifications.
- Context packs: 28 total, scopes `primary=26` / `secondary=2`.
- Canonical pack identities are unique.

### Invented sample names

Hard failure was converted to drop-and-warn:

- 3 warnings recorded on the successful run.
- Unsupported sample-name strings were removed from classification rows.
- Stage 2 still completed classification and context-pack construction.

### Token soft/hard

Provider provenance examples (no payloads):

- Soft targets exist per task (`12000` profile/section, `10000` table
  semantics, `8000` chunk classification).
- `effective_input_limit` is dynamic from model context window + safety margin
  (observed ~49971–58163), not the old hardcoded ceilings.
- `soft_limit_exceeded_count=3` on the successful usage report.
- One chunk-classification pro call used ~34759 input tokens against soft
  8000, still under the dynamic hard limit.
- `maximum_full_request_tokens=31359`.

### Provenance

- `provider_provenance=deepseek`
- `provider_runs` recorded with configured/resolved model, tier, prompt
  version, routing policy version, cache hit, token counts, soft target, and
  effective input limit.

## Can Stage 3 start?

**Yes, with caveats.**

Ready:

- Stage 2 formal artifact set for this document validates.
- Table recovery + figure-axis demotion behave as intended on the pilot PDF.
- Primary/secondary pack split and canonical identities hold.
- Dynamic token hard limit and DeepSeek provenance are present.
- Resume returns completed artifacts without new billable calls.

Carry into Stage 3 planning:

1. Invented sample-name warnings are expected under current model behavior;
   Stage 3 must not treat dropped names as grounded entities.
2. Soft-limit overruns are common on long section/chunk batches; monitor
   `soft_limit_exceeded_count` and batching, but do not treat soft overrun as
   hard failure.
3. Partial-stage checkpoint currently re-executes earlier stages unless the
   completed stage already satisfies `stop_after`; provider cache prevented
   extra billable cost here, but Stage 3 orchestration should not assume
   partial checkpoint skips provider work without cache.

## Artifact locations (local only)

- Stage 2 output root:
  `data/real_data/literature/03_stage2/documents/real/LIT-1424950D5CED/`
- Route validation:
  `data/evaluation/deepseek_route_validation_v1_3.csv`
  `data/evaluation/deepseek_route_validation_v1_3.md`
