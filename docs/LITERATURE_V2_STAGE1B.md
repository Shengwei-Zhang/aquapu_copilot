# Literature V2 Stage 1B Hardening

Stage 1B is limited to evidence, identity, versioning, Gold exclusion, artifact
validation, and read-only source-file preflight. It does not classify documents,
execute OCR/providers, calculate chemistry, resolve relations, persist database
rows, or change review/release state.

## Locator and indexing conventions

Canonical locator version: `evidence-locator-v1.0`.

- `pdf_page_index` is zero-based and refers to physical PDF order.
- `printed_page_label` is display metadata and is never converted into an index.
- `source_page_id`, `source_block_id`, `source_table_id`, and `source_cell_ids`
  are stable artifact IDs.
- table row/column indices are zero-based.
- `table_header_path` is ordered outermost-to-innermost.
- character offsets are zero-based, start-inclusive, end-exclusive offsets into
  the selected raw source object.
- logical text line ranges remain one-based and inclusive for compatibility.
- bounding boxes are `[x0, y0, x1, y1]` in source-page coordinates.

Raw source text is immutable. Cleaned text may be used only through the
versioned deterministic normalization rules, and every such match records an
`EvidenceMatchLog`. Fuzzy matching never produces `valid`.

Legacy inline `EvidenceAnchor` input remains accepted. Package-level
normalization assigns deterministic evidence IDs and collects anchors in
`DocumentPackage.evidence_anchors`. `canonical_document_package_payload()`
serializes ProcedureStep, TestMethod, and Measurement with `evidence_ids` only;
`document_package_from_canonical_payload()` is the explicit read path.

## Evidence-source rules

- `primary_experiment` and `primary_test_method` may validate normally.
- `patent_claim` returns `claims_only`.
- `abstract` and `conclusion` return `secondary_source_only`.
- OCR evidence below 0.90 confidence returns `ocr_review_required`.
- references and model-generated summaries cannot be silently promoted to
  primary experimental evidence.

## Formal artifact version matrix

| Artifact | Result |
|---|---|
| All Stage 1B pins exactly supported | `valid` |
| No `artifact_contract_version`, but old V2 files/checksums are valid | `valid_legacy` |
| New formal artifact missing any required pin/file/provenance | `incomplete` |
| Unsupported future or mismatched schema/field/locator/contract version | `incompatible` |
| Unreadable JSONL, checksum/count/locator/evidence/source-hash failure | `corrupt` |
| Source hash matches frozen Gold content | `excluded_gold` |

Formal `corpus-v2-artifact-v1.0` pins:

- `schema_version=literature-v2.0`
- `field_dictionary_version=pu-literature-fields-v1.0`
- `locator_version=evidence-locator-v1.0`
- `artifact_contract_version=corpus-v2-artifact-v1.0`
- `normalization_version=literature-text-normalization-v1`
- `artifact_type=literature_v2_parse`
- exact `source_hash`
- execution provenance

Prompt and routing versions are required only when execution provenance is
`provider`.

## Test-method identity

New peel records use stable `adhesion.peel_strength`. Dry/wet state and angle are
part of `TestMethod.method_identity_key`, together with conditioning medium and
duration, temperature, humidity, substrate pair, specimen width, and test rate.
Legacy `adhesion.dry_peel`, `adhesion.wet_peel`, and angle-specific codes remain
readable but are not required for new records.

## Gold exclusion

Manifest validation and discovery compare actual source SHA-256 bytes with
configured frozen-Gold hashes or explicitly documented hash prefixes. Filename,
directory, metadata, and document ID do not affect exclusion. The public
checkout lacks the legal source documents and therefore records the historical
12-hex content prefixes; deployments holding the sources must record full
SHA-256 values without modifying Gold assertion files.

## File preflight and Stage 2 dependencies

Stage 1B adds standalone, read-only checks for PDF EOF/xref/page readability and
DOCX central-directory/CRC/`word/document.xml`. They are deliberately not wired
into parser execution, because changing parser failure artifacts is a Stage 2
behavioral decision.

Deferred to Stage 2:

- choose whether preflight failure produces a typed failed parse artifact;
- repair PDF table/block/caption links and retain cell correction logs;
- assign parser-generated canonical evidence anchors during extraction;
- execute OCR or select OCR text;
- classify sections/chunks and enforce primary/secondary source labels from
  parsed structure;
- implement provider prompts, semantic extraction, relation resolution,
  chemistry calculations, persistence, and review workbook changes.
