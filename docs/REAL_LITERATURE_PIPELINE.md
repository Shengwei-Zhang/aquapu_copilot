# Real Literature Corpus Pipeline

## Scope

The real-literature workflow is review-first. Original PDFs under
`data/real_data/literature/` are immutable inputs and are excluded from Git.
No unreviewed metadata or experiment extraction may update the formal
experiment tables, vector index, or model-training data.

## Phase 1 deterministic artifacts

The canonical artifact layout is:

```text
data/registry/pilot_manifest.csv
data/interim/{document_id}/document.json
data/interim/{document_id}/pages.jsonl
data/interim/{document_id}/tables.jsonl
data/interim/{document_id}/parse_report.json
```

The manifest owns deterministic fields: document ID, hash, filename, relative
path, file size, page count, native-text/OCR flags, duplicate ID, parser status,
parser identity, and parse-quality score. LLM output cannot overwrite them.

The workspace snapshot used for Phase 2 did not contain these declared Phase 1
files. `scripts/prepare_pilot_corpus.py` is therefore a bounded compatibility
builder. It creates artifacts for at most ten selected records and defaults to
three. It does not alter PDFs.

```bash
python scripts/prepare_pilot_corpus.py --limit 3
```

## Phase 2 review artifacts

Metadata enrichment writes:

```text
data/review/metadata/{document_id}.json
data/review/metadata/metadata_enrichment_results.csv
```

Experiment processing writes:

```text
data/interim/{document_id}/experiment_candidates.json
data/review/experiments/{document_id}/raw_extractions.jsonl
data/review/experiments/{document_id}/merged_experiments.json
data/review/experiments/{document_id}/extraction_report.json
```

All extracted values carry status, raw and normalized values, units, exact
quote, page, optional table ID, method, confidence, and warnings. Confidence
never replaces evidence.

See [DeepSeek Literature Extraction](DEEPSEEK_LITERATURE_EXTRACTION.md) for the
pilot commands, review UI, cache, evaluation, and approved import.
