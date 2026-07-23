# Literature V2 Repository Audit — Stage 0

Date: 2026-07-22
Scope: repository inspection only; no runtime, schema, migration, prompt, routing, or configuration behavior was changed.

## 1. Executive verdict

The repository does contain a substantial Literature V2 parse foundation, so the documented Phase 0/Phase 1A state is not fictitious. It is not, however, uniformly complete.

The narrow safety claims are well supported: V2 has a separate parse-artifact model, content-hash inventory, four local format adapters, explicit unavailable-OCR behavior, read-only manifest validation, dry-run reporting, one-document parsing, frozen-Pilot ID refusal, and no batch/real/provider/database/review path. The 19 new V2 tests pass together with the entire existing deterministic suite.

The broader quality claims need qualification. Configuration versions are fields rather than pinned invariants; a maintained manifest can admit a custom ID unrelated to its hash and can evade frozen-Gold exclusion if identical Gold content is assigned a different ID; OCR decisions are recorded but no available adapter is executed; table-cell normalization corrections are discarded; several locator links are incomplete; non-PDF profile page counts conflict with parse summaries; and the per-document V2 artifact manifest is not validated by the existing `artifacts validate` command.

Accordingly, the documented statement “Phase 0 and Phase 1A are implemented” is best read as **a usable artifact-only parse skeleton with several partial contracts**, not as a finished parser/quality/OCR layer and not as any semantic extraction milestone.

### Status vocabulary

- **Complete**: the claimed narrow behavior is implemented, wired, and directly tested.
- **Partial**: the core exists, but material behavior, invariants, or test coverage is absent.
- **Missing**: no concrete implementation was found.
- **Inconsistent**: two repository contracts or behaviors disagree in a way that can misstate state or provenance.

### Overall status

| Area | Status | Audit conclusion |
|---|---|---|
| Phase 0 configuration and manifest foundation | Partial | Typed models and validation exist, but version pinning, ID/hash invariants, status semantics, and content-based Gold validation are incomplete. |
| Phase 1A parser adapter foundation | Partial | PDF/DOCX/TXT/Markdown adapters work locally; optional OCR execution, resilient error artifacts, and some table/locator provenance are incomplete. |
| Provider/database/review isolation | Complete | V2 parse-one has no provider, database, or review wiring; real mode and frozen IDs are refused. |
| V2 artifact namespace isolation | Partial | Paths and writes are isolated, but V2 artifact manifests have no reader/validator and are outside the release artifact graph. |
| Semantic Literature V2 (profile through approved facts) | Missing | Correctly not claimed: no V2 profile/section/chunk/sample/formulation/procedure/measurement/review orchestration is wired. |

## 2. Claimed Phase 0/1A capability matrix

Every capability claimed in `PROJECT_SPEC.md` and the “Literature V2 parse foundation” section of `README.md` is traced below to its implementation and direct tests.

| Claimed capability | Concrete implementation | Direct test(s) | Status | Audit note |
|---|---|---|---|---|
| Validated `literature-v2.0` configuration | `backend/domain/literature_v2.py::LiteratureV2Config`, `PageQualityConfig`, `OCRConfig`, `GoldCompatibilityConfig`; `backend/services/literature/corpus_manifest.py::load_literature_v2_config`; `config/literature_extraction_v2.yaml` | Indirectly loaded by all tests in `tests/unit/test_literature_v2_manifest.py`; no invalid-config/version test | Partial | Pydantic validates shape, but `schema_version` and `artifact_version` accept arbitrary strings and lists are not checked against the supported enums/extensions used by the registry. |
| Validated corpus-manifest contract | `CorpusManifestEntry`, `ManifestValidationReport`; `read_manifest`; `validate_manifest` | `test_validate_manifest_checks_parent_and_gold_exclusion`, `test_manifest_rejects_absolute_source_path`, `test_validate_manifest_is_read_only` | Partial | Schema/files/hash/parent/duplicate checks exist. `document_id` is not required to match type+hash, `duplicate_of` is not validated, and row status is not enforced by parse-one. |
| Stable content-hash IDs | `corpus_manifest.py::stable_document_id`, `discover_corpus_entries` | `test_stable_document_id_uses_type_prefix_and_hash`, `test_discovery_preserves_existing_id_after_rename` | Partial | Newly discovered files get hash-derived IDs and existing IDs survive renames. A maintained manifest may use any regex-valid ID, and discovery assigns new files `UNK-*` because it does not classify document type. |
| Duplicate detection and non-duplication | `discover_corpus_entries`; duplicate groups in `validate_manifest` | `test_discovery_collapses_duplicate_sha_without_new_id` | Partial | Discovery collapses same-content files and validation catches one hash mapped to multiple IDs. Duplicate path/status/`duplicate_of` semantics are not validated, and parse-one does not refuse rows marked `duplicate`. |
| Frozen two-document Gold exclusion | YAML `gold_compatibility.excluded_document_ids`; `discover_corpus_entries`; `validate_manifest`; `corpus_inventory.py::parse_one` | `test_validate_manifest_checks_parent_and_gold_exclusion`, `test_parse_one_refuses_real_mode_and_gold_id` | Partial | ID-based refusal is sound. Discovery recognizes Gold by the first 12 hash characters, but maintained-manifest validation checks only the ID; identical Gold content under a different ID can evade the gate. |
| Provider-neutral parser interface and registry | `parsers/base.py::LiteratureParser`, `ParserBase`; `parsers/__init__.py::parser_for_source` | Adapter tests exercise concrete classes; no protocol/registry test | Complete | The parse contract is local and provider-neutral. Registry selection itself is not directly tested. |
| Native PDF adapter | `parsers/pdf.py::PDFLiteratureParser`, `_extract_tables` | `test_pdf_keeps_every_page_and_marks_blank_for_ocr` | Partial | Preserves every PDF page, blocks, bboxes, quality signals, and tables/cells. No direct PDF-table test; all text blocks are typed `paragraph`; table blocks/captions/printed labels are not linked; malformed/zero-page handling is incomplete. |
| DOCX adapter | `parsers/docx.py::DOCXLiteratureParser`, `_iter_blocks`, `_convert_table` | `test_docx_preserves_heading_list_and_table_cells` | Partial | Paragraph order, styles, lists, and tables are retained. Physical pagination/bboxes are unavailable by design; document-open errors are not converted to a failed artifact; merged cells, headers/footers, footnotes, images, and captions are not represented. |
| TXT adapter | `parsers/text.py::TextLiteratureParser`, `_parse_plain_text` | `test_invalid_utf8_is_explicit_and_not_replaced` | Partial | Strict UTF-8 and explicit encoding failure exist, but no successful TXT parse test exercises paragraph/line locators. |
| Markdown adapter | `TextLiteratureParser`, `_parse_markdown`, `_markdown_table` | `test_markdown_preserves_structure_tables_and_line_locators` | Complete | ATX/setext headings, lists, fenced blocks, tables, and line locators are covered for the advertised parse foundation. |
| Explicitly unavailable OCR adapter | `parsers/ocr.py::OCRAdapter`, `UnavailableOCRAdapter`, `OCRPageResult` | `test_empty_page_requires_unavailable_ocr`, `test_pdf_keeps_every_page_and_marks_blank_for_ocr` | Complete | It fails explicitly and never fabricates OCR. This is not an implemented OCR fallback. |
| Optional page-level OCR execution contract | `PageQualityMetrics`, `OCRDecision`; `page_quality.py::decide_ocr`; `PDFLiteratureParser.__init__(ocr_adapter=...)` | Decision tests only | Missing | The PDF parser never calls `OCRAdapter.recognize_page`; even an available/enabled adapter remains `pending`. `config.ocr.enabled` is ignored by parse-one, which hardcodes `enable_ocr=False`. |
| `SourceDocument`/`SourcePage`/`SourceBlock` contracts | `backend/domain/literature_v2.py` classes; builders in each adapter | All four parser tests | Partial | Raw/selected/cleaned text, source checksum, reading order, and links exist. `section_id`/parent links are unused; PDF printed labels are always null; DOCX/TXT use null `page_index` plus logical/unavailable pagination. |
| Unambiguous page indexing and locators | `SourcePage.page_index` (zero-based), computed `page_number`, `PaginationStatus`; `SourceBlock` bbox or line range | PDF, DOCX, and Markdown parser tests | Partial | The base convention is explicit. `DocumentProfile.page_count` is `0` for DOCX/TXT while `ParseRunSummary.page_count` is `1`; table/cell locators for non-PDF formats depend on IDs and row/column rather than line/page. |
| Table/cell artifacts | `SourceTable`, `SourceTableCell`; PDF `_extract_tables`; DOCX `_convert_table`; Markdown `_markdown_table` | DOCX and Markdown parser tests | Partial | Stable table/cell IDs and raw/cleaned values exist. PDF tables are untested; cells are nested rather than separately emitted; PDF table `block_id` is null; cell correction logs are discarded in all three table builders. |
| Deterministic correction logs | `text_normalization.py::normalize_text`, `TextCorrection`; `corrections.jsonl` writer | `test_normalization_preserves_input_and_logs_each_change` | Partial | NUL, Unicode/full-width, English hyphenation, and whitespace changes are logged. Page and block normalization can duplicate corrections; cell corrections are dropped; configured preserve flags are not applied; Chinese unit/degree/OCR-confusion rules from the V2 brief are not implemented. |
| Deterministic page-quality and OCR-required decisions | `page_quality.py::assess_page_quality`, `decide_ocr` | Four tests in `test_literature_v2_page_quality.py`; PDF blank/two-column assertions | Partial | Character, language, replacement, fragmentation, duplicate-line, symbol, scan, and column-risk metrics exist. Repeated header/footer detection is page-local, `header_footer_candidates` is unused, and OCR-required-unavailable pages do not necessarily make the document summary partial. |
| Read-only manifest validation CLI | `backend/cli.py::_corpus_command` → `validate_manifest` | `test_validate_manifest_is_read_only` | Complete | Returns 0/1 by validity and does not write in the tested path. |
| Dry-run inventory that never overwrites the maintained manifest | `corpus_inventory.py::inventory_corpus`, `_manifest_diff`; `write_manifest` to report namespace | `test_inventory_missing_manifest_writes_proposal_only_to_dry_run` | Complete | Generates `proposed_manifest.csv` and `manifest_diff.json`; never writes the supplied manifest. `--no-dry-run` is exposed and writes under the non-dry report root, though still not the maintained manifest. |
| One-document local parsing CLI | `corpus_inventory.py::parse_one`; `backend/cli.py::_corpus_command` | `test_parse_one_dry_run_writes_no_formal_artifact_or_database`, `test_parse_one_mock_local_writes_versioned_artifact_set`, `test_parse_one_refuses_real_mode_and_gold_id` | Complete | Dry-run writes only a quality report; mock-local writes formal parse artifacts; real is refused. A single unrelated invalid manifest row blocks parsing, and eligible status is not checked. |
| Isolated `corpus-v2` JSON/JSONL/report namespaces | V2 settings in `backend/core/config.py`; `artifacts.py::write_v2_parsed_artifact`; `.gitignore` | `test_parse_one_dry_run_writes_no_formal_artifact_or_database`, `test_parse_one_mock_local_writes_versioned_artifact_set` | Partial | Paths are isolated and eight expected files are tested. The writer overwrites an existing same-ID artifact set, lacks a V2 manifest verifier, and is not registered in `ArtifactManifestService`. |
| No profiling/classification/extraction/provider/database/review/full-corpus behavior | Absence from V2 CLI and `parse_one`; real-mode refusal | Three parse-one integration tests plus full repository suite | Complete | `DocumentProfile` is only a manifest-derived placeholder. There is no V2 profile/section/chunk/A–G prompt path, batch process command, DB repository, or V2 workbook. |

## 3. Repository inspection by subsystem

### 3.1 Literature domain models and the PU field contract

There are three model generations, with different responsibilities:

1. `backend/domain/extraction_schemas.py` is the early evidence-first, flattened Pilot extraction (`ExtractedField`, `LiteratureExperimentExtraction`).
2. `backend/domain/unified_extraction_schemas.py` is the rich Pilot artifact hierarchy (`DocumentPackage`, `ExperimentSeries`, `Sample`, `FormulationComponent`, `ProcedureStep`, `TestMethod`, `Measurement`, `EvidenceAnchor`, `Provenance`, `RecordLineage`). It preserves the required `Document -> ExperimentSeries -> Sample -> Measurement` hierarchy and should remain the semantic compatibility base.
3. `backend/domain/literature_v2.py` is a parse-source layer (`SourceDocument`, page/block/table/cell, manifest, quality, parse summary). It is not a PU semantic extraction model and should not become a third competing semantic hierarchy.

The required next design decision is therefore a **PU field contract**, before prompts or migrations:

| PU contract area | Reusable current symbol | Minimal missing contract |
|---|---|---|
| Document/profile | `Document`, `DocumentProfile` | One canonical document type/language enum, typed patent/thesis metadata, profile evidence and confidence. |
| Series/sample identity | `ExperimentSeries`, `Sample`, `RecordLineage` | Canonical name, aliases, role, base sample, relation type, explicit changes, inheritance status; sourced vs derived facts must be distinct. |
| Material/formulation | `Material`, `FormulationComponent`, `ComponentRole` | Typed PU material role, quantity kind (mass/volume/mol/phr/equivalent/solids basis), raw+normalized unit/value, basis, explicit material-property evidence, normalization status. |
| Procedure | `SynthesisProcedure`, `ProcedureBranch`, `ProcedureStep` | Typed operation, branch/step order, feed rate, atmosphere, equipment, endpoint, pressure/vacuum, and per-field raw/normalized values with evidence. |
| Test method | `TestMethod` | Property family/name, instrument, geometry, substrate/surface preparation, film/coat, cure/bond/conditioning, environment, rate, aging/immersion, and evidence per field. |
| Measurement | `Measurement`, `CategoricalMeasurement` | Non-null `sample_id` and `test_method_id`, numeric/range/categorical value union, replicate/statistic/uncertainty/failure mode, table cell link, and per-field evidence. |
| Evidence/locator | `EvidenceAnchor`, `SourceBlock`, `SourceTableCell` | A locator union supporting PDF page+bbox, table+cell, and logical file+line; source quote/hash, parse source, OCR confidence, and normalization allowance. |
| Derived values | `RecordLineage`, `Provenance` | First-class derived fact with formula/version, input fact IDs, warnings, and `not_computable`; never materialize inheritance as source evidence. |

Current semantic risks include nullable `Measurement.test_method_id`, a loosely typed `TestMethod.conditions`, duplicated procedure temperature/duration representations, and multiple incompatible evidence/page conventions. Those should be settled at the contract level before any prompt schema is added.

### 3.2 Parsers, pages, blocks, tables, and cells

The new adapters should be extended, not rebuilt. `ParserBase.verify_source` already provides corpus containment and checksum verification; `link_blocks`, `stable_id`, `checksum_text`, and `make_summary` are reusable. The highest-value corrections are small:

- execute an injected OCR adapter only for pages whose deterministic decision is `pending`, retaining native and OCR text;
- make document status reflect required-unavailable/failed OCR when selected evidence is insufficient;
- retain table-cell normalization corrections and link PDF tables to table blocks/captions;
- reconcile non-PDF profile/summary page counts and define the canonical logical locator;
- turn parser-open failures into typed failed artifacts consistently across PDF/DOCX/text;
- test PDF tables, valid TXT, registry selection, malformed files, and artifact checksum verification.

This foundation detects a possible two-column page but does not repair reading order. It does not implement cross-page/multilevel/merged/rotated table reconstruction. Those are later parser extensions, not reasons to replace the current adapters.

### 3.3 `PathResolver` and path safety

`backend/core/config.py::PathResolver` makes Settings independent of the current working directory, and all six V2 paths are resolved in `Settings.resolve_project_paths`. `ParserBase.source_path` and `_resolve_corpus_path` correctly prevent a manifest-relative path from escaping its corpus root.

Limitations:

- `PathResolver.resolve` itself does not enforce containment and accepts absolute paths outside the project; the CLI also resolves a user-supplied manifest this way.
- V2 output roots are independently configurable and are not checked to be under the intended corpus/report namespace.
- `_display_path` reduces an external path to its basename, which can make reports ambiguous.
- No V2-specific Settings/PathResolver test covers environment overrides, containment, or namespace separation.

### 3.4 DeepSeekRouter, prompts, cache, and usage

No V2 parse command calls an LLM. Existing reusable infrastructure is strong:

- `backend/llm/routing/router.py::DeepSeekRouter` is the single policy-backed router.
- `TaskType` and `config/deepseek_routing.yaml` define 21 existing scenarios from deterministic validation through Pro/max audit.
- `RoutedExecutor` provides strict Pydantic response validation, local JSON repair, no silent fallback, versioned cache keys, and usage logging.
- `StructuredExtractionRunner` and `UnifiedStructuredExtractionRunner` provide legacy compatibility caches and extraction task records.
- `backend/services/literature/prompts.py::load_prompt` requires an embedded `PROMPT_VERSION` for the three early and twelve unified prompts.

V2 A–G prompts and task schemas are correctly absent. When added, they should use the existing router/executor rather than a new runner. Required minimal extensions are to pass `TaskContext.document_type` and `language` (currently omitted by `_task_context`), resolve the semantically incorrect mapping of `experiment_extraction` to `MEASUREMENT_EXTRACTION`, and ensure stage/checkpoint invalidation uses prompt, schema, policy, model, and input versions. The routed cache key already contains these versions; the legacy `build_llm_cache_key` does not include routing policy/thinking mode.

### 3.5 Artifact manifests

Two unrelated manifest concepts currently coexist:

- `backend/services/artifact_manifest.py::ArtifactManifestService` validates release/Pilot artifacts and is what `python -m backend.cli artifacts validate` executes.
- `backend/domain/literature_v2.py::V2ArtifactManifest` plus `write_v2_parsed_artifact` records checksums for one parsed document.

The V2 manifest is write-only: there is no load/verify function, no dependency graph, no source-file registration, no self-verification test, and no connection to the release artifact service. `artifact_manifest.json` itself is not included in its `files` list, which is reasonable, but repeated mock-local parsing replaces the same artifact set without an explicit overwrite/checkpoint policy.

### 3.6 Human review workflow

The new V2 parse path does not change review state. Existing reusable review code is:

- `backend/services/literature/human_review.py::HumanReviewService` facade over the v3.1.1 workbook implementation;
- `human_review_v311.py::{build_review_workbook_rows, sync_human_review_log, validate_review_workbook, apply_human_review}`;
- `human_review_approval_gate` and `document_approval_gate`;
- the separate early SQLite review queue in `ExtractionReviewRepository` and `extraction_review_service.py`.

The workbook path already provides append-only log synchronization, validation, non-overwriting apply, review inheritance, and explicit AI-vs-human separation, with direct unit/integration coverage. It remains Pilot-specific: fixed workbook sheets/metadata, two-document scope, no OCR/sample-inheritance/conflict fields, and no versioned approved `DocumentPackage`/fact store. The early SQLite queue is not an immutable candidate store because a reviewed field can replace `normalized_value_json` in place.

V2 should extend the workbook service with a `corpus-v2` formatter and append-only approved facts; it should not replace the existing review rules or treat AI review as human approval.

### 3.7 Persistence and migrations

There is no migration framework. `backend/core/database.py::init_db` calls `SQLModel.metadata.create_all`, which creates absent tables but cannot alter existing SQLite tables safely.

Current SQL models are flattened experiment analytics and early review records. They do not represent pages, blocks, tables/cells, experiment series, samples/relations, procedure graphs, test methods, measurements, fact versions, or full evidence lineage. No Phase 0/1A migration or database write was found, which is correct for the documented scope.

Migration risks for later stages:

1. Adding fields to SQLModel classes will not upgrade existing SQLite databases.
2. Projecting rich sample/measurement facts directly into the current one-row characterization table loses multiplicity and conditions.
3. Existing experiment/component uniqueness constraints can collide with sample- or fact-level IDs.
4. Machine, AI-reviewed, human-edited, and human-approved facts need immutable versions and actor identity.
5. Page-index and locator changes can invalidate old provenance/workbooks.
6. Artifact, workbook, and database schema versions can drift independently.
7. Frozen two-document Pilot data must remain readable and checksum-stable.

The lowest-risk approach is artifact-first candidate/approved contracts, followed by additive V2 tables and an explicit migration tool only after the contract is approved. Projection into the legacy analytics tables should be a separate, reviewed operation.

### 3.8 CLI and orchestration

The V2 CLI currently exposes exactly three subcommands:

- `literature corpus validate-manifest`
- `literature corpus inventory`
- `literature corpus parse-one`

There is no profile, process-all, status, retry, V2 report, provider mode, database import, or V2 review command. This is consistent with Stage 0/Phase 1A boundaries. `parse-one` validates the entire manifest before selecting one row, refuses `real`, excludes configured Pilot IDs, and emits static `provider_calls=0`/`database_writes=0` fields that match the current call graph.

Points to tighten later: enforce eligible manifest status, distinguish a target-row failure from unrelated invalid rows, remove or define `--no-dry-run`, verify the source and formal artifact are not overwritten without policy, and add V2 artifact validation/status commands before batch orchestration.

## 4. Reuse and minimal-extension decisions

### Reuse without redesign

- V2 `SourceDocument`/page/block/table/cell models as the parse-source layer.
- `ParserBase`, format adapters, parser registry, page-quality scorer, and normalization pipeline.
- `DocumentPackage` hierarchy as the semantic compatibility base.
- `EvidenceAnchor`, `Provenance`, and `RecordLineage` concepts.
- `DeepSeekRouter`, `RoutedExecutor`, structured repair, usage logging, no-fallback policy, and mock provider.
- Single-document stage/checksum/run-lock patterns from `SingleDocumentPipelineService` when corpus orchestration begins.
- v3.1.1 review workbook rules, append-only log, validation, and non-overwriting apply.
- `ArtifactManifestService` validation patterns and the current V2 isolated namespaces.
- Existing deterministic unit/material normalization and evidence validators where their contracts match.

### Minimal extensions, not replacements

1. Define one canonical PU semantic fact contract and compatibility adapters to/from existing Pilot artifacts.
2. Close parser provenance gaps (OCR wiring, cell corrections, table links, locator/page-count consistency).
3. Add typed profile/section/chunk/context contracts above `SourceBlock`.
4. Add V2 router tasks/prompts through the existing executor and versioned cache.
5. Add immutable candidate/derived/approved fact artifacts before database tables.
6. Add V2 artifact verification and then document/stage checkpoints.
7. Add a `corpus-v2` formatter to the existing review service.
8. Keep the v3.1.1 Gold path frozen behind compatibility adapters.

## 5. Ordered implementation sequence, starting from the PU field contract

This sequence deliberately starts from the field contract, as required, and does not reopen the parser foundation.

1. **Approve the PU field contract.** Settle sample relations, PU material roles and quantity kinds, branch-aware procedure fields, typed test conditions, measurement value/statistic forms, source-vs-derived facts, and a locator union. Make `Measurement.sample_id` and `test_method_id` mandatory in V2 candidates.
2. **Define compatibility and version boundaries.** Map the approved contract to `DocumentPackage`, define additive defaults for old JSON, freeze the two Pilot IDs/modules/checksums, and specify candidate/derived/approved artifact versions.
3. **Close the minimal parse-source gaps.** Wire injected OCR execution, retain cell corrections, link tables/blocks/captions, reconcile logical page counts/locators, and add V2 artifact verification. Do not replace adapters.
4. **Add deterministic profile, section map, and structure-aware chunks.** Build on `SourceBlock`; include patent claims/reference exclusion, thesis chapter maps, context packs, and truncation issues.
5. **Register V2 task schemas and prompts A–G.** Use the existing router/executor; pass document type/language; keep every context bounded; make prompt/schema/policy/model versions checkpoint inputs.
6. **Implement sample graph and atomic PU fact extraction.** Produce immutable candidate facts with evidence only; resolve aliases/base/change links without copying inherited values as source facts.
7. **Add deterministic normalization, derived facts, evidence validation, conflicts, and deduplication.** Return `not_computable` for ambiguous chemistry inputs; validate cell/sample/method association before review readiness.
8. **Add per-document checkpoints and corpus orchestration.** Reuse the single-document run-state/run-lock/budget patterns; add status/retry/report only after V2 artifact validation exists.
9. **Extend the existing workbook workflow for `corpus-v2`.** Add OCR/inheritance/conflict fields and append-only human-approved fact versions; preserve AI/human separation and non-overwrite rules.
10. **Introduce additive migrations only after artifact and review contracts pass.** Add explicit schema-versioned migration infrastructure and V2 candidate/approved tables; keep projection to legacy analytics validate-only until separately approved.
11. **Run the six-document Gold gate.** Only after the contract, extraction, evidence, review, and resume tests pass; do not process the remaining corpus before the gate.

## 6. Test inventory and audit of coverage

The documented “19 new Phase 0/1A tests” count is accurate:

- `tests/unit/test_literature_v2_manifest.py`: 6 tests.
- `tests/unit/test_literature_v2_page_quality.py`: 4 tests.
- `tests/unit/test_literature_v2_parsers.py`: 4 tests.
- `tests/integration/test_literature_v2_inventory_cli.py`: 5 tests.

The tests directly cover stable IDs, rename preservation, duplicate discovery, ID-based Gold exclusion, path rejection, old package compatibility, page quality, unavailable OCR decisions, correction logs, synthetic PDF/DOCX/Markdown parsing, invalid UTF-8, read-only validation, dry-run isolation, mock-local artifact filenames, and real/Gold refusal.

Important untested behavior remains:

- invalid V2 config and exact schema/artifact version pinning;
- successful TXT parsing and parser registry selection;
- PDF table/cell extraction, table-block linkage, and table-cell correction logs;
- checksum/record-count verification of `V2ArtifactManifest`;
- content-based Gold exclusion under an alias ID;
- manifest status and `duplicate_of` semantics;
- an available OCR adapter being called and selected page text changing;
- malformed DOCX/PDF and zero-page artifacts;
- non-PDF profile/summary page-count consistency;
- V2 PathResolver environment overrides/containment;
- the committed synthetic article/patent fixture files, which are currently not referenced by tests;
- source/formal-artifact non-overwrite and repeat parse idempotency.

## 7. Validation results

Commands were run from the repository root using the checked-in project virtual environment (`.venv`, Python 3.13.3):

| Command | Result |
|---|---|
| `pytest -m "not deepseek_smoke"` | Passed: **268 passed, 1 deselected, 6 warnings** in 88.65 s. The deselected test is the opt-in real DeepSeek smoke test. |
| `ruff check .` | Passed: `All checks passed!` |
| `mypy backend scripts` | Passed: `Success: no issues found in 172 source files` |
| `python -m backend.cli llm route validate` | Passed; wrote `data/evaluation/deepseek_route_validation_v1_2.csv` and `.md`. |
| `python -m backend.cli artifacts validate` | Passed; wrote `data/evaluation/artifact_manifest_validation.csv`. |

The six pytest warnings are dependency deprecations: five SWIG/PyMuPDF import warnings and one FastAPI/Starlette `httpx` compatibility warning. No repository test failed.

The shell's default Python was also checked before selecting `.venv`; it is Python 3.9 without the project dependencies, so bare commands fail there. That is an environment limitation, not a source failure. The repository requires Python 3.11 or newer.

## 8. Remaining limitations and approval boundary

- Phase 0/1A is not fully complete under the broad wording; it is a partial but reusable parse foundation.
- No OCR engine or OCR fallback execution exists.
- No V2 semantic PU extraction, profile, section map, chunk classifier, relation resolver, normalization/derived-fact layer, evidence audit, review workbook, database persistence, six-document evaluation, or batch corpus orchestration exists.
- V2 per-document manifests are not covered by the release artifact validator.
- The current database has no migration framework or lossless V2 semantic schema.
- Passing deterministic tests validate software behavior, not extraction recall, scientific correctness, or corpus readiness.
- The frozen two-document Pilot remains a separate compatibility path and must not be regenerated by the general V2 implementation.

Stage 0 ends with this audit. Stage 1 must not begin without explicit approval.
