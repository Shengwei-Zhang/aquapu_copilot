# Synthetic Demo Data Card

## Purpose

The dataset demonstrates ingestion, validation, retrieval, analytics, modeling,
recommendation constraints, and reporting. It is not industrial formulation
knowledge.

## Contents

- 180 deterministic synthetic WPU experiments plus optional imported examples.
- Formulation components, process conditions, characterization results, and
  provenance.
- Eight synthetic technical summaries for document retrieval.
- Ten synthetic mock lab-report records and 20 field-level extraction gold cases.
- Twenty-five RAG/router cases and three recommendation-constraint cases.
- Deliberate missing values, outliers, unit variations, warning/error records,
  failed examples, and potential duplicates.

## Generation

`python scripts/generate_demo_data.py` uses a fixed random seed.  
`python scripts/seed_database.py` performs idempotent insertion and does not
overwrite existing experiment IDs.

## Known limitations

- Variables are simplified and do not represent complete reaction chemistry.
- Component and property distributions are simulated, not measured.
- Correlations were intentionally introduced for demonstration.
- Coverage of raw materials, substrates, failure modes, and test standards is
  narrow.
- Missingness and noise do not model every laboratory process.

## Appropriate use

Use for software testing, workflow demonstrations, and evaluating traceability.
Do not use for production, safety, regulatory, procurement, or formulation
decisions.

## Licensed real-data onboarding

Real datasets and literature must be registered in `data/source_manifest.json`
with a URL or DOI, explicit license, redistribution flag, SHA-256 checksum,
download date, local path, and source-to-canonical field mapping. Public builds
reject non-redistributable sources. The manifest currently contains only the
synthetic fallback because the real dataset has not yet been supplied.

After a real source is added, run
`python scripts/validate_source_manifest.py --public` and
`python scripts/ingest_source_manifest.py --public`, review the validation
report, and revise this card with coverage, missingness, units, target
definitions, known sampling bias, and train/test grouping.
