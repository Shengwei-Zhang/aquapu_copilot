# Human Review Workflow

Literature extraction is review-first. Machine-ready data is not automatically
human-approved, and neither state implies `modeling_ready`.

## State flow

```text
machine extraction
  → deterministic validation
  → modular machine audit
  → review template
  → reviewer decisions
  → append-only review log
  → approval gate
  → new approved workbook
```

The current release remains:

```text
pilot_machine_ready = true
pilot_human_approved = false
data_release_status = excluded_pending_human_review
```

## Review units

The workbook presents logical review units rather than forcing reviewers to
approve every inherited measurement independently:

- tables and table cells;
- procedure branches;
- test methods and standards;
- figures and observations;
- validation issues and review decisions;
- direct-review measurement exceptions; and
- document-level approval.

P0 units block document approval. High-risk P1 validation/review decisions must
also be closed. Review metadata includes status, reviewer, timestamp, comment,
evidence confirmation, and source-page confirmation.

## CLI

Local pilot assets are required:

```bash
python -m backend.cli literature review export
python -m backend.cli literature review validate
python -m backend.cli literature review sync
python -m backend.cli literature review apply --validate-only
```

To apply an approved review:

```bash
python -m backend.cli literature review apply \
  --review-workbook data/review/pilot_human_review_in_progress.xlsx \
  --source-workbook data/review/unified_extraction_review_v3_1_1.xlsx \
  --output data/review/unified_extraction_review_approved.xlsx
```

Apply writes a new workbook and creates a backup; it refuses to overwrite the
source workbook. Python approval rules and Excel formulas are checked for
consistency before release status can become `eda_ready`.

## Public repository boundary

Review workbooks are local artifacts. The public repository does not include
reviewer identities, timestamps, comments, source papers, in-progress
workbooks, or approved workbooks.
