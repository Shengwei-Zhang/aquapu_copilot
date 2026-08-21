# DeepSeek Literature Extraction

## Provider configuration

Set `LLM_PROVIDER=deepseek`, `DEEPSEEK_FLASH_MODEL`,
`DEEPSEEK_PRO_MODEL`, and `DEEPSEEK_API_KEY` in `.env`. The scenario router
selects the model and thinking mode; literature services do not set model names
directly. Base URL, timeouts, retries, concurrency, cache, and routing policy
are environment-backed. The application never logs keys, full prompts,
reasoning content, or document content. CI uses the mock provider.

The provider retries transient 429 and 5xx responses, validates structured JSON
with Pydantic, and makes a bounded repair request after invalid JSON or schema
failure. Extraction failures are surfaced; they are never silently replaced by
mock output.

## Evidence and field boundaries

Python owns immutable corpus fields such as hashes, paths, page counts, parser
status, and quality scores. DeepSeek may propose bibliographic, topical,
formulation, process, and property fields only when the supplied context
contains an exact quote and page. URLs, licenses, commercial availability,
industrial validation, missing measurements, and absent test standards remain
null.

Every field has one of: `extracted`, `not_found`, `ambiguous`, `parse_error`,
`validation_error`, or `needs_review`. Unsupported quotes, pages, tables,
values, or material names cannot be accepted automatically.

## Pilot workflow

The current implementation intentionally limits a run to at most ten documents;
the validation sequence uses three:

```bash
python scripts/prepare_pilot_corpus.py --limit 3

python scripts/enrich_document_metadata.py \
  --manifest data/registry/pilot_manifest.csv \
  --interim-dir data/interim \
  --output data/review/metadata \
  --limit 3

python scripts/locate_experiment_sections.py \
  --manifest data/registry/pilot_manifest.csv \
  --interim-dir data/interim \
  --limit 3

python scripts/extract_literature_experiments.py \
  --manifest data/registry/pilot_manifest.csv \
  --interim-dir data/interim \
  --output data/review/experiments \
  --limit 3 \
  --max-concurrency 3
```

Metadata context contains parser metadata, deterministic DOI candidates, the
first five pages, and at most two ending pages. Experiment context is generated
locally from keyword-ranked sections and related tables. Long theses are never
sent in full.

## Linking, materials, and units

Within one document, records merge only on exact experiment IDs after
case/space/hyphen normalization. Conflicting properties become `ambiguous`.
Records without IDs are not merged by value similarity.

Material names use `data/registry/material_dictionary.csv`: canonical name,
abbreviation, synonym, then punctuation-normalized matching. Unknown materials
remain unknown. DeepSeek cannot invent registry chemistry.

Python normalizes supported mass, fraction, temperature, time, viscosity,
strength, peel, particle-size, and solid-content units. Peel values retain test
width; unknown units become `needs_review`.

## Cache, usage, and recovery

Cache identity includes document, task, page range, table IDs, content hash,
prompt version, schema version, and model. `--resume` retains completed output;
`--force` bypasses cache. Production jobs keep one active document worker and
run independent Stage 2 and Stage 3A packs concurrently. The default global,
Flash, and Pro limits are `3`, `4`, and `3`; each accepts values from `1` to `8`.
Calls are summarized in `data/evaluation/llm_usage_report.csv` without source
content. Concurrent provider calls still reserve hard budget envelopes before
execution and atomically capture each raw response before parsing.

## Human review and import

Run the API and open the Streamlit **Literature Extraction Review** page. Stage
artifacts, inspect parsed pages/tables alongside values, and approve, edit,
reject, mark missing, or request reprocessing.

```bash
python scripts/stage_extraction_reviews.py
python scripts/import_approved_extractions.py \
  --input data/review/experiments --status approved --dry-run
```

Only approved or modified records and fields are importable. Import is
idempotent, transactional, preserves document/page/quote/method/reviewer data,
and supports a mandatory dry-run path.

## Gold set and evaluation

The two JSONL files under `evaluation/` are annotation templates. They are not
gold until a qualified reviewer changes `review_status` to `approved` and
supplies verified fields. The evaluator refuses to claim targets without ten
approved metadata records and twenty approved experiment records.

```bash
python scripts/evaluate_literature_extraction.py
```

Outputs are JSON, CSV, and Markdown under `data/evaluation/`, including required
language, document-type, and table/text subgroup metrics.

## Known limitations

- OCR is flagged but not implemented.
- Table titles depend on parser quality.
- Exact-ID linking does not resolve unnamed cross-table variants.
- Initial gold templates still require manual scientific annotation.
- Review authentication is suitable for a private demo, not an enterprise ELN.
- This phase does not vectorize literature or train property models.
