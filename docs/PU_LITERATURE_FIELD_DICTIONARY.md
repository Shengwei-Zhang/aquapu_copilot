# PU Literature Field Dictionary

Version: `pu-literature-fields-v1.0`
Semantic schema: `pu-literature-semantic-v1.0`
Normative registry: `backend/domain/pu_literature_fields.py`

## 1. Scope and hierarchy

This dictionary is the Stage 1A contract for polyurethane (PU/WPU) literature
facts. It extends the existing semantic package and preserves:

`Document -> ExperimentSeries -> Sample -> Measurement`

`literature_v2.py` remains the parse-source layer. This contract adds semantic
facts to `DocumentPackage`; it does not create a separate extraction hierarchy,
database schema, provider path, review workflow, or modeling-ready state.

Every canonical code belongs to exactly one of:

- `DocumentMetadata`
- `Sample`
- `FormulationFact`
- `ProcedureStep`
- `TestMethod`
- `Measurement`
- `DerivedFeature`
- `AggregateStatistic`
- `ModelMetadata`

The Python registry rejects duplicate codes, unknown codes, and use of a code in
the wrong storage category.

## 2. Common fact contract

New Stage 1A entities carry:

- a canonical field/property code;
- raw and normalized values and units where applicable;
- `value_basis`: `mass`, `volume`, `solids`, `phr`, `equivalent`, `molar`,
  `total_formulation`, `dry_polymer`, `as_reported`, or `other`;
- `normalization_status`;
- `review_status`;
- `schema_version` and `field_dictionary_version`;
- evidence IDs for every present source fact;
- one explicit `missing_reason` when no value is present.

Allowed `missing_reason` values are:

- `not_reported`
- `not_applicable`
- `ambiguous`
- `unresolved_reference`
- `parse_failed`
- `conflicting_sources`

The strings `N/A`, `NA`, `not available`, and `not applicable` are invalid
scientific values. They must be represented by a null value plus the appropriate
`missing_reason`.

## 3. Source facts and derived facts

`FormulationFact`, `Measurement`, `DocumentMetadataFact`,
`AggregateStatistic`, and `ModelMetadata` have `fact_origin=source`. A present
source value must reference one or more evidence IDs.

`DerivedFeature` has `fact_origin=derived`,
`calculation_method=deterministic_python`, a formula version, and input fact or
procedure-step IDs. Derived features never masquerade as reported values:

- `formulation.nco_oh_ratio.reported` stores a reported source fact;
- `derived.nco_oh_ratio` stores the deterministic calculation;
- `derived.hard_segment_fraction` and `derived.theoretical_solids` are
  deterministic calculations;
- `derived.process.tr1`, `tr2`, and `tr3` are views over ordered
  `ProcedureStep` IDs, not replacements for the source process graph.

Insufficient or ambiguous inputs produce
`calculation_status=not_computable`, a null value, and a `missing_reason`.
CAS and SMILES are permitted only with a verified deterministic dictionary or
approved-source record.

## 4. Sample and relation contract

`Sample` retains its existing identity fields and adds canonical name, aliases,
role, base sample, relation type, explicit changes, relation evidence, and
inheritance status.

Roles: `control`, `example`, `comparative_example`, `commercial_reference`,
`intermediate`, `final_product`, `unknown`.

Relations: `same_as`, `prepared_similarly_to`, `modified_from`, `control_for`,
`intermediate_for`.

Inheritance states: `explicit`, `resolved`, `unresolved`, `forbidden`.
Unresolved relations carry `ambiguous`, `unresolved_reference`, or
`conflicting_sources`; they do not copy base-sample values.

## 5. Canonical evidence locator

An evidence anchor has a stable `evidence_id`, `document_id`, exact source quote,
and an optional `canonical_locator` carrying source checksum and parse method
where known. The locator has one form:

- `pdf_page_bbox`: zero-based PDF page index and four-number bounding box;
- `table_cell`: table ID and source table-cell ID;
- `logical_line`: one-based inclusive start/end lines;
- `source_block`: source block ID.

OCR evidence additionally carries OCR confidence. Stage 1A defines this locator
contract only. Parser table/cell links, locator repair, and quote validation are
Stage 1B dependencies.

## 6. Field registry

### Document and sample

| Canonical codes | Storage |
|---|---|
| `document.title`, `document.authors_or_inventors`, `document.publication_year`, `document.doi`, `document.patent_number`, `document.institution`, `document.journal_or_assignee` | `DocumentMetadata` |
| `document.analysis.feature_count_definition`, `document.analysis.learning_curve`, `document.analysis.correlation_figure` | `DocumentMetadata` |
| `sample.identity`, `sample.role`, `sample.relation` | `Sample` |

### Formulation

All codes below use `FormulationFact`:

- `formulation.polyol`
- `formulation.diisocyanate_polyisocyanate`
- `formulation.internal_emulsifier`
- `formulation.chain_extender`
- `formulation.neutralizer`
- `formulation.catalyst`
- `formulation.solvent`
- `formulation.water_dispersion_medium`
- `formulation.crosslinker`
- `formulation.additive_filler_nanoparticle`
- `formulation.substrate`
- `formulation.nco_oh_ratio.reported`

### Process

All codes below use `ProcedureStep`:

- `process.synthesis_prepolymerization`
- `process.neutralization`
- `process.dispersion`
- `process.chain_extension`
- `process.coating`
- `process.bonding`
- `process.curing_drying`
- `process.conditioning_aging`
- `process.test_preparation`

Procedure steps are ordered and branch-aware. Their typed operation, materials,
temperature, duration, stirring speed, feed rate, atmosphere, pressure/vacuum,
endpoint, equipment, normalized parameters, and evidence remain on the source
step graph.

### Test-method context

All codes below use `TestMethod`:

- `test_method.substrate_pair`
- `test_method.surface_treatment`
- `test_method.specimen_geometry`
- `test_method.coat_weight_or_thickness`
- `test_method.cure_bond_conditioning`
- `test_method.environment`
- `test_method.rate`
- `test_method.aging_immersion`
- `dispersion.viscosity_test_condition`

An accepted measurement must resolve both a `sample_id` and `test_method_id`.
The method records property family/name, standard, instrument, geometry,
substrate/surface preparation, film/coat, cure/bond/conditioning, environment,
rate, and aging/immersion context.

### Dispersion measurements

All codes below use `Measurement`:

- `dispersion.solids_content`
- `dispersion.viscosity`
- `dispersion.particle_size`
- `dispersion.pdi`
- `dispersion.zeta_potential`
- `dispersion.ph`
- `dispersion.storage_stability`

### Adhesive and mechanical measurements

All codes below use `Measurement`:

- `adhesion.peel_strength` (preferred for new Stage 1B records; dry/wet and
  angle are TestMethod identity)
- `adhesion.dry_peel`
- `adhesion.wet_peel`
- `adhesion.peel_90_degree`
- `adhesion.peel_180_degree`
- `adhesion.lap_shear`
- `adhesion.tack`
- `adhesion.holding_power`
- `adhesion.failure_mode`
- `mechanical.tensile_strength`
- `mechanical.elongation_at_break`
- `mechanical.modulus`
- `mechanical.toughness`
- `mechanical.hardness`

### Water, thermal, optical, and surface measurements

All codes below use `Measurement`:

- `water.absorption`
- `water.contact_angle`
- `water.sliding_angle`
- `thermal.tg_dsc`
- `thermal.tg_dma`
- `thermal.hard_segment_tg`
- `thermal.soft_segment_tg`
- `thermal.td5`
- `thermal.loi`
- `optical.gloss`
- `optical.transmittance`
- `optical.yellowness`
- `surface.roughness`

### Optional functional measurements

All codes below use `Measurement`:

- `functional.corrosion_resistance`
- `functional.antibacterial`
- `functional.self_healing`
- `functional.anti_graffiti`

### Derived features

All codes below use `DerivedFeature`:

- `derived.process.tr1`
- `derived.process.tr2`
- `derived.process.tr3`
- `derived.nco_oh_ratio`
- `derived.hard_segment_fraction`
- `derived.theoretical_solids`

### Supporting-information aggregate and model fields

| Canonical codes | Storage |
|---|---|
| `aggregate.dataset.mean`, `aggregate.dataset.standard_deviation`, `aggregate.dataset.skewness`, `aggregate.dataset.kurtosis` | `AggregateStatistic` |
| `model.random_forest.n_estimators`, `model.random_forest.max_depth`, `model.random_forest.min_samples_split`, `model.random_forest.min_samples_leaf`, `model.random_forest.max_features` | `ModelMetadata` |

For WPU supporting information:

- a feature-count table defines registered fields and is document metadata;
- RF hyperparameters are model metadata;
- dataset mean/std/skewness/kurtosis are aggregate statistics;
- learning curves and correlation figures are document-level analyses;
- none of these entities has a sample association or can validate as a
  `Measurement`.

## 7. Compatibility and migration

The migration is artifact-only and additive:

- old `DocumentPackage` JSON remains readable because all new package
  collections and legacy-model fields have defaults;
- strict Stage 1A constraints activate on the new field-dictionary version;
- no SQLModel or SQLite table is changed;
- no existing Pilot/V2 artifact is rewritten;
- human-review and `modeling_ready` states are unchanged.

The repository has no database migration framework, and `create_all` cannot
safely alter existing SQLite tables. Persisting these facts therefore requires a
separately approved additive-table migration proposal after artifact and review
contracts are exercised.

## 8. Stage 1B and later dependencies

- Stage 1B defines canonical locator validation and legacy inline-evidence
  normalization; parser-produced semantic anchors remain a Stage 2 extraction
  responsibility;
- repair incomplete parser table links and retain table-cell correction logs;
- implement profile/classification/chunking and bounded provider tasks;
- implement deterministic unit normalization and chemistry calculation
  functions against these contracts;
- implement sample-relation resolution without source-value inheritance;
- add candidate/approved artifact repositories and migration tooling;
- extend, but do not replace, the human-review workbook;
- add batch/checkpoint orchestration only after artifact verification exists.
