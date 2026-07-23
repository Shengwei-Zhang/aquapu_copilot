# Literature V2 Stage 3A Report

Pilot document: `LIT-1424950D5CED`
Status: Stage 3A complete — waiting for approval before Stage 3B.

## Versions

| Item | Version |
| --- | --- |
| Stage 3A schema | `literature-stage3a-v1.0` |
| Stage 3A artifact | `corpus-v2-stage3a-v1.0` |
| Field dictionary | `pu-literature-fields-v1.0` (unchanged) |
| Locator | `evidence-locator-v1.0` |
| Routing policy | `ds-routing-v1.3` |
| Sample/formulation prompt | `literature-pu-sample-formulation-extraction-v1` |
| Procedure prompt | `literature-pu-procedure-extraction-v1` |
| Test/measurement prompt | `literature-pu-test-measurement-extraction-v1` |
| Completeness audit prompt | `literature-pu-extraction-completeness-audit-v1` |
| Stage 2 input artifact | `corpus-v2-stage2-v1.1` |

## Changed files (implementation)

- `backend/domain/literature_stage3a.py` — candidate envelope / coverage / report schemas
- `backend/domain/literature_v2.py` — Stage3A config hook
- `backend/domain/unified_extraction_schemas.py` — canonical sample evidence strip for serialize↔deserialize stability
- `backend/services/literature/stage3a_pipeline.py` — extraction pipeline, checkpoint, artifact validation
- `backend/services/literature/stage3a_validation.py` — evidence/sample/field/table validation
- `backend/prompts/literature_v2/pu_*_extraction_v1.txt` (+ completeness audit)
- `backend/llm/routing/task_types.py`, `config/deepseek_routing.yaml`, `policies` wiring
- `backend/cli.py` — `stage3a-one` / `stage3a-pilot-one` / `stage3a-report`
- `backend/services/artifact_manifest.py` — Stage3A child validation
- `config/literature_extraction_v2.yaml` — `stage3a` section
- `tests/unit/test_literature_v2_stage3a.py`
- `docs/LITERATURE_V2_STAGE3A.md`

## Candidate counts (pilot)

| Type | Count | Validated | Dropped |
| --- | ---: | ---: | ---: |
| sample_mention | 10 | 10 | 0 |
| formulation_fact | 64 | 25 | 39 |
| procedure_step | 20 | 14 | 6 |
| test_method | 6 | 6 | 0 |
| measurement | 15 | 15 | 0 |
| **Total** | **115** | **70** | **45** |

Aggregate report counters:

- validated: 70
- dropped: 45
- quarantined: 0
- conflict: 0
- unresolved: 0
- completeness repair count: 1

Dropped formulation facts are dominated by `unknown_field_code` for model short codes that have no safe dictionary mapping (`mole_ratio`, `mole_percent`, `monomer_loading`). Mapped aliases such as `polyol` → `formulation.polyol` validated after Python normalization.

## Table row coverage

Two Stage 2 `data_table`s. Python coverage status:

- extracted: 14
- header/empty/unrelated/unresolved: 0 in final report

No validated facts reference any of the five `figure_axis` tables.

## Completeness audit

- Completeness audit route executed (Pro, thinking enabled).
- One bounded repair pass recorded (`completeness_repair_count=1`).
- Repair results re-entered the same evidence validation path.
- Model-suggested missed evidence IDs are retained in `extraction_coverage.json`; Python coverage remains authoritative.

## Provider / routing / budget

Successful extracted run usage (stored in `usage_report.json`):

- provider: DeepSeek
- real_provider_calls: 2 (plus 6 cache hits on the recovery rerun after validation hardening)
- mock_calls: 0
- fallback_calls: 0
- routes observed: sample/formulation Flash + Pro-complex, procedure Flash, test/measurement Flash + Pro-complex, completeness Pro
- initial attempt hit `max_output_tokens` during repair; failure path was hardened to keep partial candidates, then a cache-assisted rerun completed under the stated 20 / 160k / 60k envelope

Explicit `--resume` after a completed checkpoint:

- `resumed=true`
- wall-clock ~1.6s
- no new provider execution (usage counters unchanged from stored report)

## Manual spot check

Checked:

- all sample candidates: `WBPU/MLA-0` … `WBPU/MLA-4` validated via exact evidence / table-linked packs
- both data tables: formulation cells recovered to physical cell evidence IDs; mechanical table measurements validated with sample-code dependency resolution
- procedure steps: 14 validated, order retained from evidence; no invented Tr1/Tr2/Tr3
- test methods: 6 validated
- measurements: 15 validated (`min(10, n)` satisfied); none orphaned into a formal Measurement model (Stage 3A remains candidate-only)
- dropped/conflict/unresolved issues: primarily `unknown_field_code`, plus a few `value_not_in_evidence` and one `coverage_gap`

Safety confirmations:

- no validated facts from 5 `figure_axis` tables
- no validated source facts solely from secondary packs / Abstract-Conclusion-only packs
- Stage 2 hallucinated `sample_names` do not create samples by themselves
- table numeric facts that validated carry cell provenance after Python recovery
- no orphan Measurement upgrade into formal DocumentPackage
- raw values such as `0.040` / `32` retained without unit conversion
- provider DeepSeek; mock=0; fallback=0
- resume adds zero new billable calls

## Offline verification

```text
pytest -m "not deepseek_smoke"   # 348 passed, 1 deselected
ruff check .                     # All checks passed
mypy backend scripts             # Success: no issues found in 179 source files
python -m backend.cli llm route validate
python -m backend.cli artifacts validate
```

## Recommendation

**Conditional yes for Stage 3B**, with these follow-ups preferably addressed first or early in 3B:

1. Stronger prompt/schema pressure for dictionary field codes (`formulation.*`, not bare `mole_ratio`).
2. Prefer one context pack per extraction call (or require model-local `context_pack_id`) to avoid batch attribution ambiguity; Python pack-resolution is now in place as a safety net.
3. Keep unit conversion / inheritance / derived features deferred — Stage 3A correctly left normalization pending.

Stage 3A stops here pending approval.
