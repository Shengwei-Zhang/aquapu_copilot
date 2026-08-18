# Literature V2 Stage 4B-1

Native-text heterogeneous document pilot (Chinese patent + thesis/dissertation)
with evidence-bound DeepSeek review **suggestions**. Stops before human review,
import, database write, Stage 4B-2, and full-corpus batch.

## Scope

| In scope | Out of scope |
| --- | --- |
| One `patent` (zh) + one thesis/dissertation | Remaining ~37 documents |
| Native-text PDF only (`ocr_required=false`) | OCR fallback / OCR APIs |
| Stage 2 → 3A → 3B → 3C → 4A export/validate | Auto-fill `review_decision` |
| Evidence-bound LLM suggestion columns | Treating LLM as `human_accepted` |
| Resume with new billable calls = 0 | Import / DB / Stage 4B-2 |

Regression baseline `LIT-1424950D5CED` Stage 3C / 4A / 4A.2 artifacts must remain
unchanged (no re-call DeepSeek on that document).

## Documents (pilot)

| Kind | Document ID | Notes |
| --- | --- | --- |
| Chinese patent | `PAT-666252D84970` | Registered via CorpusManifest; Gold-hash excluded |
| Thesis | `THS-EF260825E03E` | Native-text body; cover/back may be sparse |

Rights: private research holding; PDFs and generated artifacts are Git-ignored.

## CLI

```bash
# End-to-end (requires AQUAPU_ALLOW_REAL_API=true + DEEPSEEK_API_KEY)
python -m backend.cli literature corpus stage4b1-one \
  --document-id PAT-666252D84970 \
  --allow-real-api

# Resume check (expect resume_new_billable_calls=0)
python -m backend.cli literature corpus stage4b1-resume-check \
  --document-id PAT-666252D84970

# Offline suggestions only
python -m backend.cli literature corpus stage4b1-one \
  --document-id PAT-666252D84970 \
  --allow-real-api \
  --deterministic-llm-review
```

Document budgets (hard caps; no auto-raise):

| Kind | max billable calls | max input | max output |
| --- | ---: | ---: | ---: |
| Patent | 24 | 200000 | 80000 |
| Thesis | dynamic cumulative plan | dynamic cumulative plan | dynamic cumulative plan |

Thesis recovery budgets are computed from cumulative usage plus estimated
remaining work: calls use 130% headroom plus five calls, input uses 130%, and
output uses 150%. The absolute safety limits are 200 billable calls, 7,000,000
input tokens, and 2,500,000 output tokens. Existing usage is never reset; a
plan above any limit returns `budget_plan_exceeded` before a provider call.

## OCR policy

Preflight (`stage4b1_preflight`) checks PDF open, per-page native text, critical
experiment/example pages, character coverage, and locator/words availability.

- Accept: `native_text=true`, `ocr_required=false`, `ocr_status=not_required`
- Reject critical scan/empty: `status=unsupported_for_current_pilot`,
  `provider_calls=0` (never call DeepSeek on textless pages)

## Evidence-bound review assistant

Routes (policy `ds-routing-v1.3`):

- `literature_evidence_bound_review` → Flash (simple / single-evidence / numeric match)
- `literature_evidence_bound_review_ambiguous` → Pro thinking/high
  (tables, multi-evidence, cross-pack, patent inheritance, method identity, derived)

DeepSeek input per row includes entity structure, source quote, page/table/cell/
header provenance, linked Sample/TestMethod, extraction prompt/version,
validation issues, allowed field codes/units, Evidence_Index, and adjacent
context.

Model may only return suggested decision / corrections / existing evidence IDs /
reason / confidence / risk flags. It must not invent EvidenceAnchors, field
codes/units, write human `review_decision`, or treat claims/secondary/reference
as primary source facts.

Python re-validates:

1. suggested evidence exists and is bound to the entity
2. corrected value locatable in evidence quotes
3. corrected field code/unit from allow-lists
4. sample/method linkage valid
5. DerivedFeature formula/trace present
6. unverifiable → `defer`
7. extractor/reviewer agreement recorded

Invalid suggestions become `defer` / `rejected_by_validator`.

Outputs under `data/real_data/literature/10_stage4b1/documents/real/<DOC>/`:

- `llm_review_suggestions.jsonl`
- `llm_review_issues.jsonl`
- `llm_provisional_document_package.json` (`status=llm_validated_provisional`)
- `llm_review_report.json` (agreement, accept/correct/reject/defer, Python
  rejects, risk-level counts, human-review required rows, tokens/cache)
- Stage 4A `review_workbook.xlsx` with independent LLM suggestion columns

Human columns (`review_decision`, corrections, comments) are snapshotted and
must remain unchanged after suggestion write.

Status vocabulary (mutually exclusive for this stage):

| Status | Meaning |
| --- | --- |
| `human_accepted` | reserved for post-human-import only — never written by LLM path |
| `llm_suggested` | model output before/without Python gate |
| `llm_validated_provisional` | passed Python gate; **not** human accept |
| `unresolved` | deferred / incomplete validation |

## Human review policy (advisory for Stage 4B)

- All high-risk rows
- All extractor/reviewer disagreements
- ≥10% random sample of low-risk agree rows
- Escalate sample rate or stop auto-pass if sample finds errors
- Resume must add `0` billable provider calls (cache/checkpoint)

## Code touchpoints

| Area | Paths |
| --- | --- |
| Domain | `backend/domain/literature_stage4b1.py`; Stage 4A LLM columns |
| Preflight / rules | `stage4b1_preflight.py`, `stage4b1_rules.py` |
| Orchestration | `stage4b1_pipeline.py` |
| LLM review | `stage4b1_llm_review.py`, prompt `evidence_bound_review_v1.txt` |
| CLI | `literature corpus stage4b1-one`, `stage4b1-resume-check` |
| Routing | `literature_evidence_bound_review(_ambiguous)` |
| Tests | `tests/unit/test_literature_v2_stage4b1.py` |

## Stop conditions

After both pilots + resume + baseline hash check + offline gates: **stop**.
Do not import workbooks, do not enter Stage 4B-2, do not start the 40-doc corpus.
