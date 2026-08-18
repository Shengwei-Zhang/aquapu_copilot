# Literature V2 Canary Batch Report

Batch: `literature-v2-canary-r1`

| Document | Type | Status | Calls | Input | Output | Formal facts | Review rows |
|---|---|---:|---:|---:|---:|---:|---:|
| LIT-BE96EA1BB581 | journal_article | stopped | 18 | 83440 | 25592 | 0 | not generated |
| PAT-7A94C83A6C17 | patent | stopped | 2 | 17704 | 1817 | 0 | not generated |
| LIT-E41A64C91F28 | master_thesis | stopped | 28 | 117513 | 56493 | 0 | not generated |

## Scale gate

Result: `not_ready`. Recommended next batch: **3 documents**.

DeepSeek was the only provider; mock, fallback, OCR, database writes, and workbook imports remained zero.

## Fail-closed findings

No document reached Stage 3A. The journal and thesis exhausted their frozen semantic-call allowances during Stage 2 section mapping; the patent stopped on a document-profile schema mismatch. No Stage 4A workbook was generated, so actual human-review row counts are not available.

The frozen plan materially underestimated Stage 2 request cardinality. Continuing would require a separately approved remediation plan; no unused transport allowance was converted into semantic work.

### LIT-BE96EA1BB581

- Status: `stopped`; blocking stage: `Stage 2`.
- Usage: 18 calls, 83440 input tokens, 25592 output tokens.
- Routes: `{"flash/disabled/none": 17, "pro/disabled/none": 1}`.
- Raw-response capture: 18; coverage=100.0%.
- Blocking detail: `ProviderBudgetExceeded: max_semantic_calls exceeded; CanaryExecutionError: Stage2 artifact validation failed`.
- Stage 3A/3B/3C/4A: not executed; workbook: not generated.

### PAT-7A94C83A6C17

- Status: `stopped`; blocking stage: `Stage 2`.
- Usage: 2 calls, 17704 input tokens, 1817 output tokens.
- Routes: `{"flash/disabled/none": 1, "pro/disabled/none": 1}`.
- Raw-response capture: 2; coverage=100.0%.
- Blocking detail: `ValidationError: 1 validation error for Stage2DocumentProfile
ambiguous_section_titles
  Value error, Resolved profile fields require evidence_ids [type=value_error, input_value={'value': [], 'unresolved... section titles found.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.13/v/value_error; ValidationError: 3 validation errors for Stage2DocumentProfile
likely_experimental_regions.value.str
  Input should be a valid string [type=string_type, input_value=[{'title': '实施例', '...preparation examples.'}], input_type=list]
    For further information visit https://errors.pydantic.dev/2.13/v/string_type
likely_experimental_regions.value.int
  Input should be a valid integer [type=int_type, input_value=[{'title': '实施例', '...preparation examples.'}], input_type=list]
    For further information visit https://errors.pydantic.dev/2.13/v/int_type
likely_experimental_regions.value.list[str].0
  Input should be a valid string [type=string_type, input_value={'title': '实施例', 'p... preparation examples.'}, input_type=dict]
    For further information visit https://errors.pydantic.dev/2.13/v/string_type`.
- Stage 3A/3B/3C/4A: not executed; workbook: not generated.

### LIT-E41A64C91F28

- Status: `stopped`; blocking stage: `Stage 2`.
- Usage: 28 calls, 117513 input tokens, 56493 output tokens.
- Routes: `{"flash/disabled/none": 1, "pro/disabled/none": 26}`.
- Raw-response capture: 27; coverage=100.0%.
- Blocking detail: `ProviderBudgetExceeded: max_semantic_calls exceeded; CanaryExecutionError: Stage2 artifact validation failed`.
- Stage 3A/3B/3C/4A: not executed; workbook: not generated.
