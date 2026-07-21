# Data and Copyright Policy

## Public repository

The public AquaPU R&D Copilot repository may contain:

- synthetic demonstration records;
- compact, de-identified fixtures;
- Gold assertions;
- schemas and prompts;
- minimal source quotes required by tests; and
- aggregate validation statistics and checksums.

It must not contain:

- unlicensed full-text papers;
- user-uploaded private documents;
- private or large-scale corpora;
- reviewer identities or in-progress review workbooks;
- raw provider responses containing sensitive content;
- databases, vector indexes, caches, or trained model artifacts; or
- API keys, tokens, passwords, or environment secret files.

## User-supplied literature

Original papers are not distributed with this repository. Users are
responsible for supplying documents they are legally entitled to process and
for complying with publisher terms, copyright law, institutional policy, and
data-retention requirements.

## Demonstration data

`data/demo/` is synthetic and exists only to demonstrate software behavior. It
must not be interpreted as validated industrial formulation knowledge.

`evaluation/gold/` contains compact assertions used for regression tests. It
does not contain or substitute for the source publications.

## Review and persistence

Extracted values require evidence and human review. Model output must not be
written directly to a formal experiment database. Only explicitly approved
copies may cross the review gate, and `modeling_ready` requires a separate data
fitness assessment.

## Local-only paths

The following paths are runtime or private boundaries and are excluded from
Git:

- `data/real_data/`
- `data/raw/`
- `data/interim/`
- `data/review/`
- `data/cache/`
- `data/evaluation/` except the explicitly allow-listed readiness report
- local databases, uploads, vectors, models, and reports
