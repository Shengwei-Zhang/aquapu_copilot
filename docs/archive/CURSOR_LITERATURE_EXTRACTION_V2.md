# AquaPU R&D Copilot — Literature Extraction V2

> **Archived implementation brief:** retained for design lineage only. Paths,
> milestones, and instructions below describe the historical implementation
> request and are not the current execution contract. Use
> [`README.md`](../../README.md) and [`docs/PROJECT_SPEC.md`](../PROJECT_SPEC.md)
> for current guidance.

## Cursor implementation brief

This document is intended to be placed in the project root and executed by Cursor Agent.
It upgrades the current two-document pilot into a reviewable mixed corpus workflow for
approximately 40 Chinese/English journal papers, patents, and theses.

---

## 0. Non-negotiable implementation rules

1. Inspect the existing repository before editing. Reuse existing domain models, services,
   repositories, DeepSeekRouter, review workflow, artifact manifest, cache, provenance,
   and CLI patterns. Do not create a parallel literature system.
2. Preserve the hierarchy:
   `Document -> ExperimentSeries -> Sample -> Measurement`.
3. Never send a complete PDF or thesis to DeepSeek. Only send bounded context packs.
4. Every extracted fact must retain evidence. A value without source evidence is invalid.
5. Model output is never approved automatically. Only human-approved copies may become
   `modeling_ready`.
6. Deterministic Python owns IDs, joins, unit conversion, calculations, validation,
   deduplication, and database writes. DeepSeek performs bounded classification,
   extraction, relation resolution, and audit.
7. Preserve current mock mode, CI behavior, no-hardcoded-key rule, and non-overwriting
   apply semantics.
8. If an equivalent file/class/function already exists, extend it instead of adding a
   duplicate implementation.
9. Keep the current public source-only boundary. Raw papers, provider responses,
   workbooks, caches, databases, and OCR outputs remain ignored local artifacts.
10. Work in small commits. After every task, run tests, Ruff, and mypy.

---

## 1. Goal and scope

Add **Milestone 9: Mixed Literature Corpus Extraction V2**.

Supported sources:

- Chinese and English journal papers;
- Chinese and English patents;
- master and doctoral theses;
- PDF, DOCX, TXT, and Markdown;
- native-text PDFs and scanned pages requiring page-level OCR fallback.

The V2 pipeline must extract and connect:

- document metadata and document type;
- chapter/section/page structure;
- experiment series and sample definitions;
- sample aliases, control samples, parent/base samples, and changed variables;
- formulation components and quantities;
- procedure branches and ordered process steps;
- test methods, standards, specimen/substrate conditions;
- numeric and categorical measurements;
- table cells, figure captions, observations, and exact source evidence;
- conflicts, unresolved references, low-confidence OCR, and review issues.

Out of scope:

- chemical structure recognition from images;
- chart digitization as an automatic approved source;
- handwritten OCR guarantee;
- autonomous data approval;
- autonomous chemistry calculations that cannot be deterministically verified.

---

## 2. Recommended processing strategy for a 40-document corpus

Do not optimize primarily for API savings. Optimize for recall and traceability.
For this corpus size, classify all usable non-reference chunks after deterministic
section filtering. Embeddings are optional for candidate ranking and RAG, but must not
be the sole extraction gate.

Pipeline:

```text
raw documents
  -> corpus inventory and file hashing
  -> page-level parse and quality assessment
  -> selective OCR fallback
  -> document profile and section map
  -> structure-aware chunks
  -> chunk classification
  -> bounded context-pack assembly
  -> sample graph extraction
  -> formulation extraction
  -> procedure extraction
  -> test-method and measurement extraction
  -> cross-block/table/sample resolution
  -> deterministic normalization and calculations
  -> evidence validation
  -> machine audit and conflict detection
  -> review workbook
  -> append-only human approval
  -> approved structured copy and approved RAG facts
```

---

## 3. Corpus directory and manifest

Add local-only directories through `PathResolver` and `.gitignore`:

```text
data/corpus/raw/
data/corpus/parsed/
data/corpus/ocr/
data/corpus/checkpoints/
data/corpus/provider_responses/
data/corpus/review/
data/corpus/approved/
data/corpus/reports/
```

Add a manifest model and generated files:

```text
data/corpus/corpus_manifest.jsonl
data/corpus/corpus_manifest.csv
```

Each manifest row must include:

```json
{
  "document_id": "LIT-<CONTENT_HASH>",
  "source_path": "...",
  "sha256": "...",
  "file_type": "pdf|docx|txt|md",
  "document_type": "journal_article|patent|master_thesis|doctoral_thesis|report|unknown",
  "language": "zh|en|mixed|unknown",
  "page_count": 0,
  "has_text_layer": true,
  "ocr_required_pages": [],
  "parse_status": "pending|parsed|partial|failed",
  "extraction_status": "pending|running|review_ready|approved|failed",
  "duplicate_of": null
}
```

Duplicate source files are detected by SHA-256 and never processed twice.

---

## 4. Domain-model changes

First locate current literature Pydantic/SQLModel contracts. Add only missing fields.
Create a migration or idempotent schema upgrade compatible with the current SQLite setup.

### 4.1 DocumentProfile

```python
class DocumentType(str, Enum):
    journal_article = "journal_article"
    patent = "patent"
    master_thesis = "master_thesis"
    doctoral_thesis = "doctoral_thesis"
    report = "report"
    unknown = "unknown"

class DocumentLanguage(str, Enum):
    zh = "zh"
    en = "en"
    mixed = "mixed"
    unknown = "unknown"
```

Fields:

- `document_id`
- `document_type`
- `language`
- `title`
- `authors_or_inventors`
- `year`
- `doi`
- `patent_number`
- `institution`
- `journal_or_assignee`
- `page_count`
- `source_hash`
- `profile_confidence`
- `profile_evidence_ids`

### 4.2 SourcePage and SourceBlock

Fields:

- document/page identifiers;
- PDF page index and printed page label;
- parse method: native, DOCX, OCR;
- text density and quality score;
- OCR confidence;
- bbox when available;
- section path;
- block type: heading, paragraph, table, table_caption, figure_caption,
  footnote, claim, example, reference, header_footer;
- raw text and cleaned text;
- previous/next block IDs.

### 4.3 Sample graph

Extend `Sample` with:

- `canonical_sample_name`
- `aliases`
- `sample_role`: control, example, comparative_example, commercial_reference,
  intermediate, final_product, unknown;
- `base_sample_id`
- `relation_type`: same_as, prepared_similarly_to, modified_from, control_for,
  intermediate_for;
- `explicit_changes`
- `inheritance_status`: explicit, resolved, unresolved, forbidden;

Do not materialize inherited values as source facts. Store inherited values as derived facts
with lineage to both the base fact and change statement.

### 4.4 Formulation facts

Material role enum should cover at least:

- polyol;
- diisocyanate/polyisocyanate;
- internal emulsifier;
- chain extender;
- neutralizer;
- catalyst;
- solvent;
- water/dispersion medium;
- crosslinker;
- additive/filler/nanoparticle;
- substrate;
- unknown.

Store both raw and normalized values:

- source material name;
- canonical material name;
- abbreviation;
- CAS/SMILES only when verified from a deterministic dictionary or approved source;
- mass, volume, amount of substance, phr, equivalents, solids-basis amount;
- raw unit and normalized unit;
- molecular weight, hydroxyl value, functionality, NCO content when explicitly provided;
- evidence IDs;
- extraction confidence and normalization status.

### 4.5 Procedure steps

Each procedure is an ordered branch-aware graph, not a flat `Tr1/Tr2/Tr3` record.

Fields:

- `procedure_id`, `branch_id`, `step_index`;
- operation: dry, charge, dissolve, mix, heat, react, feed, neutralize, disperse,
  chain_extend, degas, coat, press, cure, age, wash, test_precondition, other;
- materials added;
- temperature and duration;
- stirring speed, feed rate, atmosphere, pressure/vacuum;
- endpoint or NCO measurement;
- equipment/vessel;
- source and normalized units;
- evidence IDs.

Machine-learning features such as `Tr1/Tr2/Tr3` are derived later and never replace the
source process graph.

### 4.6 Test method and measurement

Every measurement must point to a `sample_id` and `test_method_id`.

Test method fields:

- property family and property name;
- standard;
- instrument;
- specimen geometry and dimensions;
- substrate pair and surface treatment;
- film/adhesive thickness or coat weight;
- curing/bonding/conditioning conditions;
- test temperature/humidity;
- loading/crosshead/shear rate;
- immersion/aging medium and duration;
- evidence IDs.

Measurement fields include raw and normalized value/unit, categorical result,
replicate/statistic information, uncertainty, failure mode, table-cell reference,
and evidence IDs.

Required polyurethane/adhesive vocabulary:

- solids content, viscosity, shear rate, particle size, PDI, zeta potential, pH,
  storage stability;
- tensile strength, elongation at break, modulus, toughness, hardness;
- dry/wet peel strength, 90/180 degree peel, lap shear, tack, holding power,
  adhesion/cohesive failure mode;
- water absorption, water contact angle;
- Tg by DSC/DMA, Td5%, LOI;
- gloss, transmittance, yellowness, roughness;
- corrosion, antibacterial, self-healing, anti-graffiti when explicitly reported.

---

## 5. Parser and OCR upgrade

### 5.1 Parser adapters

Create or extend a provider-neutral parser interface:

```python
class DocumentParser(Protocol):
    def parse(self, path: Path) -> ParsedDocument: ...
```

Adapters:

- native PDF parser using the existing dependency where possible;
- DOCX parser;
- text/Markdown parser;
- OCR adapter behind configuration and optional dependency.

Do not introduce a required heavy dependency into default CI. OCR must be optional and
mockable. Prefer page-level OCR, never re-OCR a whole native-text document.

### 5.2 Page quality gate

For each page compute deterministic quality signals:

- extracted character count;
- alphanumeric/CJK ratio;
- replacement-character ratio;
- repeated header/footer ratio;
- line fragmentation;
- empty-page status.

Route only low-quality pages to OCR. Save both native and OCR text and record which one
was selected. Never silently overwrite source text.

### 5.3 Chinese text normalization

Add deterministic normalization for:

- full-width punctuation and digits;
- Chinese degree/unit variants;
- whitespace and broken line joins;
- hyphenated English words across line breaks;
- common OCR confusions in units only when unambiguous;
- Chinese section numbering such as `第一章`, `1.2.3`, `实施例`, `对比例`.

Every correction must retain `raw_text` and a correction log.

---

## 6. Document mapping and chunking

### 6.1 Document profile pass

Use deterministic rules first, then a bounded DeepSeek call when ambiguous.
Determine document type, language, title, identifier, and likely experimental regions.

Special section rules:

- patents: claims, description, examples, comparative examples, preparation examples;
- theses: abstract, literature review, chapter experiments, chapter summaries,
  conclusions, appendices;
- papers: experimental/materials and methods, results tables, supporting information.

### 6.2 Structure-aware chunks

Chunk by headings, paragraphs, tables, captions, and patent examples. Do not split by
character count alone.

Default configuration:

```yaml
chunking:
  target_tokens: 900
  max_tokens: 1500
  overlap_tokens: 150
  short_block_merge_tokens: 220
  include_previous_blocks: 1
  include_next_blocks: 1
  max_context_pack_tokens: 6000
```

Tables are stored as structured cells when possible and also rendered as a plain-text
representation. Table title, header, footnotes, and nearby explanatory paragraph are kept
together in a context pack.

### 6.3 Reference exclusion

Deterministically label bibliography/reference blocks and exclude them from extraction.
Keep them available for ordinary literature RAG if desired.

---

## 7. DeepSeek extraction passes

Add versioned prompts under the existing `backend/prompts/` structure. Each prompt returns
strict JSON validated by Pydantic. Use existing structured repair, cache, usage accounting,
and routing policy.

### Pass A — chunk classifier

Route: Flash/non-thinking.

Output:

```json
{
  "relevant": true,
  "categories": ["sample_definition", "formulation", "procedure", "test_method", "measurement"],
  "sample_names": ["WPU-3"],
  "requires_previous_context": true,
  "requires_next_context": false,
  "requires_table_context": true,
  "confidence": 0.95,
  "reason": "short evidence-bound reason"
}
```

Allowed categories:

- metadata;
- sample_definition;
- formulation;
- procedure;
- test_method;
- measurement;
- observation;
- figure_caption;
- discussion_only;
- claims_only;
- reference;
- irrelevant.

### Pass B — sample graph

Route: Flash/thinking for simple cases; Pro/high for patents, cross-table definitions,
`prepared similarly`, `同实施例`, `除……外其余相同`, and thesis cross-chapter references.

Output sample nodes, aliases, parent relations, explicit changes, and unresolved references.

### Pass C — formulation extraction

Route: Flash/non-thinking for clear prose/table rows; escalate complex tables to Pro/high.

Rules:

1. Extract atomic facts only.
2. Missing values are `null`.
3. Do not calculate totals, phr, NCO/OH, or hard-segment content in the LLM.
4. Do not copy a base formulation into a derivative sample unless the relation is explicit.
5. Each field includes evidence quote and evidence locator.
6. Preserve multiple amounts and units separately.

### Pass D — procedure extraction

Route: Flash/thinking; Pro/high for branch reconstruction.

Extract ordered steps and branch conditions. Distinguish synthesis, dispersion, film/coating
preparation, bonding, curing, aging, and testing preparation.

### Pass E — test method and measurements

Route: Flash/non-thinking for clear table rows; Pro/high for multi-level headers and
sample-to-column mapping.

Never store a measurement without resolving its sample and test context. Unresolved rows
must enter the review queue instead of being guessed.

### Pass F — relation resolver

Route: Pro/high.

Input only the bounded set of relevant facts, sample graph, table maps, and evidence.
Resolve:

- sample aliases;
- table columns to sample IDs;
- base/control inheritance;
- `same procedure except...` references;
- patent example/comparative-example mappings;
- thesis chapter duplicate summaries;
- duplicate measurements repeated in abstract/conclusion.

### Pass G — critical audit

Route: Pro/max only for records with conflicts, low OCR confidence, unresolved sample links,
complex inheritance, or evidence validation failure.

Audit output is a verdict and issue list; it must not silently rewrite approved data.

---

## 8. Document-type-specific rules

### 8.1 Patents

- Treat `实施例/Example` and `对比例/Comparative Example` as candidate experiment series.
- Claims are legal scope statements, not experimental facts. Label `claims_only` and do not
  import claimed ranges as measured or executed experiments.
- A generic description is background unless explicitly tied to an example.
- Preserve patent number, priority/publication date when present, assignee, and inventors.
- Resolve tables referencing example numbers before extracting measurements.

### 8.2 Theses

- Build a chapter/section map before extraction.
- Experimental chapters are processed separately but share a document-level material alias
  dictionary.
- Abstract, chapter summary, and conclusion may repeat results. Mark them as secondary
  mentions and do not create duplicate measurements when primary table/text evidence exists.
- Preserve thesis institution, degree type, author, year, and chapter provenance.

### 8.3 Chinese/English mixed documents

- Preserve source-language quotes.
- Canonical property/material names are English internal enums, while display names may be
  bilingual.
- Maintain a versioned bilingual synonym dictionary, not prompt-only mappings.

---

## 9. Deterministic normalization and chemistry calculations

Create or extend a normalization service. It must never modify source facts.
Produce derived fields with calculation lineage.

Deterministic operations:

- temperature conversion between Celsius and Kelvin;
- time conversion to minutes/hours;
- mass/volume/amount unit conversion;
- percent and fraction normalization;
- `phr` conversion only when the reference basis is explicit;
- total solvent/water volume only from explicitly linked portions;
- NCO/OH index only when molecular weight/functionality or equivalent values are sufficient;
- hard-segment mass fraction only with a versioned formula and explicitly approved material roles;
- duplicate/near-duplicate detection;
- range checks and impossible-unit checks.

Every derived value includes:

- formula/version;
- input fact IDs;
- missing-input status;
- calculation warnings;
- derived value/unit.

If required inputs are ambiguous, return `not_computable`, never infer them.

---

## 10. Evidence validation

A field is evidence-valid only when:

1. its evidence locator exists;
2. the quoted evidence is found in the selected source block/cell after allowed normalization;
3. the evidence supports the value and sample association;
4. the evidence source is not only a claim, bibliography, or model-generated summary;
5. OCR-derived evidence carries OCR confidence and review requirements.

Add automated checks for:

- quote mismatch;
- sample mismatch;
- table row/column mismatch;
- unit not present in evidence;
- value not present in evidence;
- unsupported inherited value;
- duplicate measurement;
- conflict between prose and table;
- secondary-summary duplication.

---

## 11. Human review workbook V2

Extend the existing workbook layer; do not replace it.

Sheets:

1. `Documents`
2. `Sections_and_OCR`
3. `Experiment_Series`
4. `Samples_and_Relations`
5. `Formulations`
6. `Procedure_Steps`
7. `Test_Methods`
8. `Measurements`
9. `Conflicts_and_Issues`
10. `Approval_Summary`

Review columns include:

- machine value;
- raw value/unit;
- normalized value/unit;
- document/page/section/table/cell;
- exact quote;
- parse method and OCR confidence;
- model route and prompt version;
- evidence status;
- machine audit status;
- reviewer decision: approve, edit, reject, unresolved;
- reviewer comment;
- immutable source fact ID.

Applying a workbook is append-only and non-overwriting. Edited reviewer values become a new
human-approved version with lineage to the machine fact.

---

## 12. Batch orchestration and checkpoints

Implement target CLI commands following existing CLI conventions:

```bash
python -m backend.cli literature corpus inventory \
  --source-dir data/corpus/raw

python -m backend.cli literature corpus profile \
  --manifest data/corpus/corpus_manifest.jsonl \
  --mode mock

python -m backend.cli literature corpus process \
  --manifest data/corpus/corpus_manifest.jsonl \
  --mode real \
  --allow-real-api \
  --resume \
  --max-documents 6

python -m backend.cli literature corpus status
python -m backend.cli literature corpus retry --status failed
python -m backend.cli literature corpus report
python -m backend.cli literature review export --scope corpus-v2
python -m backend.cli literature review validate --scope corpus-v2
python -m backend.cli literature review apply --scope corpus-v2 --validate-only
```

The exact command names may be adapted to the existing Typer/argparse structure, but the
capabilities and safety behavior are required.

Checkpoint granularity:

- parse;
- OCR;
- profile;
- section map;
- chunk classification;
- sample graph;
- formulation extraction;
- procedure extraction;
- measurement extraction;
- relation resolution;
- normalization;
- evidence validation;
- audit packaging;
- review export.

A resumed run must skip completed content-addressed steps whose inputs, prompt version,
routing policy, and schema version are unchanged.

Add concurrency with conservative defaults and provider rate-limit handling. Provider errors,
JSON failures, schema failures, and evidence failures have separate statuses and retry rules.

---

## 13. Configuration

Add `config/literature_extraction_v2.yaml` and validate it through Pydantic settings.
Do not hardcode model names.

Example:

```yaml
schema_version: literature-v2.0
prompt_version: pu-extraction-v2.0

corpus:
  max_concurrent_documents: 2
  max_concurrent_calls: 4
  resume: true

parsing:
  enable_ocr: true
  ocr_text_density_threshold: 0.15
  preserve_page_images: false

chunking:
  target_tokens: 900
  max_tokens: 1500
  overlap_tokens: 150
  max_context_pack_tokens: 6000

routing_scenarios:
  document_profile: literature_profile
  chunk_classification: literature_chunk_classify
  sample_graph_simple: literature_sample_graph_simple
  sample_graph_complex: literature_sample_graph_complex
  formulation_extract: literature_formulation_extract
  procedure_extract: literature_procedure_extract
  measurement_extract: literature_measurement_extract
  relation_resolve: literature_relation_resolve
  critical_audit: literature_critical_audit

limits:
  max_calls_per_document: 500
  max_input_tokens_per_document: 1000000
  max_output_tokens_per_document: 300000

review:
  require_review_for_ocr_below: 0.90
  require_review_for_inheritance: true
  require_review_for_conflict: true
```

Set limits high enough for the corpus but retain explicit hard limits, usage reports, and refusal
when real-mode safeguards are missing.

---

## 14. Gold set and evaluation

Before processing all documents, choose six representative Gold documents:

- one native-text English paper;
- one native-text Chinese paper;
- one complex-table paper;
- one Chinese patent;
- one English patent;
- one thesis with cross-chapter sample references.

Manually label a compact but meaningful Gold subset, not the entire documents.

Evaluation dimensions:

- page parse coverage;
- OCR routing accuracy;
- relevant-chunk recall;
- sample-name and alias accuracy;
- base/change relation accuracy;
- formulation field precision/recall/F1;
- process-step ordering accuracy;
- measurement value/unit accuracy;
- sample-measurement association accuracy;
- test-condition completeness;
- evidence quote/locator validity;
- unsupported-fact rate;
- duplicate-fact rate;
- review workload.

Initial acceptance targets:

- 100% of accepted facts have evidence locators and quotes;
- unsupported accepted fact rate = 0;
- relevant-chunk recall >= 97% on Gold;
- sample identity/alias accuracy >= 95%;
- formulation value/unit accuracy >= 95%;
- measurement value/unit accuracy >= 93%;
- sample-measurement association accuracy >= 95%;
- deterministic resume does not repeat unchanged API calls;
- no claims-only patent range becomes an experiment;
- no abstract/conclusion duplicate becomes a second measurement when primary evidence exists.

These are engineering acceptance targets, not scientific validation claims.

---

## 15. Test plan

Add unit tests for:

- document type and language detection;
- Chinese section headings and patent example parsing;
- page quality scoring and OCR routing;
- chunk boundaries and context packs;
- sample relation graph and inheritance rules;
- patent claims exclusion;
- thesis duplicate-summary handling;
- unit normalization;
- NCO/OH `not_computable` behavior;
- table row/column sample resolution;
- evidence quote validation;
- cache/checkpoint invalidation by prompt/schema/policy version;
- workbook append-only apply;
- CLI dry-run/mock/real safety gates.

Add fixtures with synthetic Chinese and English snippets. Do not commit copyrighted papers.

Required final checks:

```bash
pytest -m "not deepseek_smoke"
ruff check .
mypy backend scripts
python -m backend.cli llm route validate
python -m backend.cli artifacts validate
```

---

## 16. Implementation sequence for Cursor

### Task 1 — Repository audit

- Map existing literature models, services, parsers, router scenarios, prompts, review workbook,
  artifact manifest, CLI, tests, and local paths.
- Produce `docs/LITERATURE_V2_REPO_AUDIT.md` with reuse decisions.
- Make no behavior changes in this task.

### Task 2 — Milestone specification and config

- Add Milestone 9 to `PROJECT_SPEC.md` and README roadmap/current limitations without claiming
  completion.
- Add the validated V2 configuration and path settings.
- Add manifest contracts.

### Task 3 — Parser, page quality, and optional OCR

- Implement adapters and quality gate.
- Preserve raw/cleaned/OCR text and provenance.
- Add synthetic tests.

### Task 4 — Document profile, section map, and chunking

- Implement document-type-specific mapping.
- Add structure-aware chunks and context packs.
- Add patent/thesis/Chinese fixtures.

### Task 5 — Schema extensions and repositories

- Add only missing fields and migrations.
- Keep old records readable.
- Add idempotency and lineage tests.

### Task 6 — Versioned extraction prompts and routing

- Add all passes A-G.
- Register scenario names in the existing router policy.
- Reuse structured repair, cache, and usage accounting.

### Task 7 — Sample graph and cross-reference resolver

- Implement alias/base/change logic and derived inheritance lineage.
- Add patent and thesis tests.

### Task 8 — Formulation, procedure, method, and measurement extraction

- Implement separate bounded passes and Pydantic contracts.
- Ensure every field carries evidence.

### Task 9 — Normalization and evidence audit

- Implement deterministic normalization/calculations.
- Add evidence and conflict validators.

### Task 10 — Corpus orchestration and CLI

- Implement inventory, profile, batch process, resume, retry, status, and report.
- Maintain real-mode safeguards and hard limits.

### Task 11 — Review workbook V2

- Extend workbook sheets and append-only apply.
- Add review validation tests.

### Task 12 — Gold evaluation and six-document pilot

- Create synthetic test fixtures plus a local-only Gold workflow.
- Run six representative documents first.
- Do not process the remaining corpus until the six-document report passes the acceptance gate.

### Task 13 — Remaining corpus

- Process documents in batches of 5-8.
- Review conflicts and low-confidence OCR after every batch.
- Generate a final corpus report with counts by document, sample, fact type, issue type,
  provider route, tokens, cost/usage if available, and human approval status.

---

## 17. Required final deliverables

Cursor must finish with:

- updated `PROJECT_SPEC.md` and README sections;
- `docs/LITERATURE_EXTRACTION_V2.md`;
- `docs/LITERATURE_V2_REPO_AUDIT.md`;
- `config/literature_extraction_v2.yaml`;
- parser/OCR quality gate;
- schema/repository extensions;
- versioned prompts and routing scenarios;
- corpus CLI and resumable checkpoints;
- extended review workbook;
- synthetic bilingual/patent/thesis tests;
- six-document local pilot report template;
- passing deterministic tests, Ruff, mypy, route validation, and artifact validation.

Do not mark Milestone 9 complete until the six-document Gold gate and human review workflow have
both been exercised successfully.

---

## 18. Master prompt to paste into Cursor Agent

```text
Read PROJECT_SPEC.md, AquaPU_Copilot_README.md if it exists, README.md, docs/ARCHITECTURE.md,
docs/DEEPSEEK_ROUTING.md, docs/HUMAN_REVIEW_WORKFLOW.md, the literature domain models,
services, repositories, prompts, artifact manifest, CLI, and tests before editing.

Implement “Milestone 9: Mixed Literature Corpus Extraction V2” according to
CURSOR_LITERATURE_EXTRACTION_V2.md.

The corpus contains about 40 Chinese/English papers, patents, and theses. Upgrade the existing
pilot instead of building a parallel pipeline. Preserve Document -> ExperimentSeries -> Sample ->
Measurement, evidence-bound fields, DeepSeekRouter, structured repair, content-addressed cache,
usage accounting, modular audit, human review, append-only apply, mock defaults, real-mode safety
gates, and source-only public repository boundaries.

Start with Task 1 only: audit the current repository and write
docs/LITERATURE_V2_REPO_AUDIT.md. The audit must list existing reusable classes/functions/files,
missing capabilities, proposed minimal modifications, migration risks, and an ordered implementation
plan. Do not implement behavior changes until the audit is complete. Then show me the audit and wait
for approval before starting Task 2.
```
