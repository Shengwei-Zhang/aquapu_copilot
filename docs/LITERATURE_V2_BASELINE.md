# Literature Extraction V2 Baseline

## Scope

This baseline freezes the repository before any Literature V2 semantic
extraction. The implemented state is **parse-foundation only** (Phase 0 and
Phase 1A). It does not include document profiling, chunk classification,
sample/formulation/process/performance extraction, provider execution, review
state changes, database persistence, or full-corpus processing.

## Versions

- Routing policy: `ds-routing-v1.2`
- V2 schema: `literature-v2.0`
- V2 artifact namespace: `corpus-v2`
- Existing unified Pilot schema:
  `unified-literature-pilot-finalization-v3.1.1`

## Test baseline

Command:

```bash
pytest -m "not deepseek_smoke"
```

Result recorded on 2026-07-22:

- `268 passed`
- `1 deselected` (opt-in real-provider smoke test)
- `6 warnings`
- The result includes 19 new Phase 0/1A tests; all 249 selected pre-existing
  tests passed.

Additional checks:

- `ruff check .`: passed
- `mypy backend scripts`: passed, 172 source files checked

The older release snapshot documented in `README.md` remains `223 passed` with
one optional provider smoke test skipped; it is historical and was not
rewritten.

## Gold compatibility freeze

Excluded IDs:

- `LIT-BF8CB545F1A3`
- `LIT-BCAE462C8926`

Frozen modules:

- `backend/services/literature/unified_preprocessing.py`
- `backend/services/literature/unified_router.py`
- `backend/services/literature/unified_linking.py`
- `backend/services/literature/unified_correction_v2.py`
- `backend/services/literature/unified_semantic_v3.py`
- `backend/services/literature/unified_hardening_v31.py`
- `backend/services/literature/unified_finalization_v311.py`
- `backend/services/literature/unified_export_v311.py`

No frozen module was modified in Phase 0/1A.

## Existing local artifact checksums

The following files were present and were read only for SHA-256 recording. They
were not regenerated or overwritten.

- `data/interim/unified/LIT-BF8CB545F1A3/final_package_v311.json`:
  `53a08de90ee392821540fc24977c56012d0b499f1c19367d21415f67e2032f5f`
- `data/interim/unified/LIT-BCAE462C8926/final_package_v311.json`:
  `4e5e915f430b550ed9dcd811e57fcc50af927aa5f9bb5357a83530f0d0f112ca`
- `data/review/unified_extraction_review_v3_1_1.xlsx`:
  `457e7519ac42189b6c18ba9ddd2a520c089ace9ec9fd8065aab7bab26842dcf4`
- `data/evaluation/unified_extraction_v3_1_1_report.json`:
  `4c6180b475c20ab98ef0388fa305d2b972fe63b0399a7707b25c27f9f52f5af9`
- `evaluation/gold/chinese_wpu_gold.json`:
  `43e6bee70409adf80f6442897c2a6a69c0c0f5b4fe299d6960927f07b287973c`
- `evaluation/gold/english_psa_gold.json`:
  `351b9385803ef3be9e3ec6dd935879e0618c20e428fc4d56a31799b1192acab1`

If these local-only Pilot artifacts are absent in another checkout, their
status must be reported as `local pilot artifact unavailable`; no checksum may
be invented.

## Corpus manifest state

The formal default manifest
`data/real_data/literature/01_manifest/corpus_manifest.csv` was unavailable.
The read-only validation command therefore returned a non-zero status with
`manifest_missing`.

Dry-run inventory generated only:

- `data/real_data/literature/06_reports/dry_run/corpus_summary/proposed_manifest.csv`
- `data/real_data/literature/06_reports/dry_run/corpus_summary/manifest_diff.json`

It found 34 unique candidate files and marked two content-hash matches as
excluded frozen Gold sources. It did not create or overwrite the formal
manifest and did not parse the corpus.

## Safety attestation

Phase 0/1A made no DeepSeek or other model-provider call, performed no database
write or migration, changed no human-review decision, did not regenerate Gold
artifacts, did not run a full-corpus parse, and did not install or execute a
heavy OCR engine.
