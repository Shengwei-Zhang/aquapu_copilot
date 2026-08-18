"""Synthetic bilingual coverage for the Stage 1A PU semantic contract."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.domain.pu_literature_fields import (
    PU_FIELD_DICTIONARY_VERSION,
    PU_FIELD_REGISTRY,
    StorageCategory,
)
from backend.domain.unified_extraction_schemas import (
    AggregateStatistic,
    CalculationStatus,
    CanonicalEvidenceLocator,
    DataReleaseState,
    DerivedFeature,
    Document,
    DocumentMetadataFact,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FactOrigin,
    FormulationFact,
    HumanReviewState,
    InheritanceStatus,
    Measurement,
    MissingReason,
    ModelMetadata,
    NormalizationStatus,
    ProcedureOperation,
    ProcedureStep,
    ReviewState,
    Sample,
    SampleRelationType,
    SampleRole,
    SynthesisProcedure,
    ValueBasis,
    VerifiedChemicalIdentity,
)
from backend.domain.unified_extraction_schemas import (
    TestMethod as LiteratureTestMethod,
)

FIXTURE_ROOT = Path(__file__).resolve().parents[1] / "fixtures" / "literature_v2"


def _anchor(evidence_id: str, quote: str, line: int) -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id="DOC-SYNTHETIC",
        pdf_page_index=0,
        canonical_locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.LOGICAL_LINE,
            line_start=line,
            line_end=line,
            source_checksum="synthetic-checksum",
            parse_method="text",
        ),
        source_quote=quote,
        evidence_method="synthetic_fixture",
    )


def _sample(sample_id: str = "S-WPU-E1") -> Sample:
    return Sample(
        sample_id=sample_id,
        document_id="DOC-SYNTHETIC",
        sample_code=sample_id,
        normalized_sample_code=sample_id,
        canonical_sample_name=sample_id,
        sample_role=SampleRole.EXAMPLE,
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-FORM"],
        schema_version="pu-literature-semantic-v1.0",
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )


def _stage1a_package() -> DocumentPackage:
    formulation_evidence = _anchor(
        "EV-FORM",
        "Sample WPU-E1 was prepared from synthetic polyol P-100 (80.0 g).",
        6,
    )
    step_evidence = _anchor(
        "EV-STEP",
        "The polyol and IPDI were charged and reacted at 80 °C for 120 min.",
        10,
    )
    method_evidence = _anchor(
        "EV-METHOD",
        "Adhesive was coated on PET/Al, dried at 70 °C, bonded, and conditioned for 24 h.",
        14,
    )
    measurement_evidence = _anchor(
        "EV-MEAS",
        "The 180-degree dry peel strength of WPU-E1 was 4.2 N/15 mm at 100 mm/min.",
        15,
    )
    aggregate_evidence = _anchor(
        "EV-AGG",
        "NCO/OH,1.52,0.18,0.11,-0.42",
        21,
    )
    model_evidence = _anchor(
        "EV-MODEL",
        "The random-forest setting used n_estimators=300 and max_depth=8.",
        23,
    )
    document_analysis_evidence = _anchor(
        "EV-DOC",
        "A learning curve and a correlation figure summarize document-level model analysis.",
        24,
    )
    procedure_step = ProcedureStep(
        step_id="STEP-1",
        procedure_id="PROC-1",
        sequence=1,
        action="react",
        operation=ProcedureOperation.REACT,
        canonical_field_code="process.synthesis_prepolymerization",
        applies_to_sample_ids=["S-WPU-E1"],
        evidence=step_evidence,
        evidence_ids=["EV-STEP"],
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        schema_version="pu-literature-semantic-v1.0",
    )
    test_method = LiteratureTestMethod(
        test_method_id="TM-PEEL-1",
        document_id="DOC-SYNTHETIC",
        property_name="180-degree dry peel",
        property_family="adhesion",
        canonical_property_code="adhesion.peel_180_degree",
        substrate_pair=["PET", "Al"],
        conditioning_conditions="24 h",
        test_rate="100 mm/min",
        evidence=[method_evidence],
        evidence_ids=["EV-METHOD"],
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        schema_version="pu-literature-semantic-v1.0",
    )
    measurement = Measurement(
        measurement_id="MEAS-PEEL-1",
        document_id="DOC-SYNTHETIC",
        sample_id="S-WPU-E1",
        test_method_id="TM-PEEL-1",
        property_name="180-degree dry peel",
        canonical_property_code="adhesion.peel_180_degree",
        raw_value=4.2,
        raw_unit="N/15 mm",
        normalized_value=4.2,
        normalized_unit="N/15 mm",
        measurement_scope="sample",
        evidence=measurement_evidence,
        evidence_ids=["EV-MEAS"],
        normalization_status=NormalizationStatus.NORMALIZED,
        review_state=ReviewState.PENDING,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        schema_version="pu-literature-semantic-v1.0",
    )
    reported_ratio = FormulationFact(
        fact_id="FACT-NCOOH-REPORTED",
        document_id="DOC-SYNTHETIC",
        sample_id="S-WPU-E1",
        canonical_field_code="formulation.nco_oh_ratio.reported",
        raw_value=1.60,
        normalized_value=1.60,
        value_basis=ValueBasis.EQUIVALENT,
        evidence_ids=["EV-FORM"],
        normalization_status=NormalizationStatus.NORMALIZED,
    )
    return DocumentPackage(
        package_id="PKG-STAGE1A-SYNTHETIC",
        schema_version="pu-literature-semantic-v1.0",
        root_dir=Path("."),
        document=Document(
            document_id="DOC-SYNTHETIC",
            filename="synthetic_article_en.txt",
            source_path="tests/fixtures/literature_v2/synthetic_article_en.txt",
            sha256="0" * 64,
            language="mixed",
            document_type="journal_article",
            page_count=1,
        ),
        samples=[_sample()],
        formulation_facts=[
            FormulationFact(
                fact_id="FACT-POLYOL",
                document_id="DOC-SYNTHETIC",
                sample_id="S-WPU-E1",
                canonical_field_code="formulation.polyol",
                material_name_raw="synthetic polyol P-100",
                raw_value=80.0,
                raw_unit="g",
                normalized_value=80.0,
                normalized_unit="g",
                value_basis=ValueBasis.MASS,
                evidence_ids=["EV-FORM"],
                normalization_status=NormalizationStatus.NORMALIZED,
            ),
            reported_ratio,
            FormulationFact(
                fact_id="FACT-OH-EQUIVALENTS",
                document_id="DOC-SYNTHETIC",
                sample_id="S-WPU-E1",
                canonical_field_code="formulation.polyol",
                material_name_raw="synthetic polyol P-100",
                raw_value=1.0,
                raw_unit="equivalent",
                normalized_value=1.0,
                normalized_unit="equivalent",
                value_basis=ValueBasis.EQUIVALENT,
                evidence_ids=["EV-FORM"],
                normalization_status=NormalizationStatus.NORMALIZED,
            ),
            FormulationFact(
                fact_id="FACT-NCO-EQUIVALENTS",
                document_id="DOC-SYNTHETIC",
                sample_id="S-WPU-E1",
                canonical_field_code="formulation.diisocyanate_polyisocyanate",
                material_name_raw="IPDI",
                raw_value=1.58,
                raw_unit="equivalent",
                normalized_value=1.58,
                normalized_unit="equivalent",
                value_basis=ValueBasis.EQUIVALENT,
                evidence_ids=["EV-FORM"],
                normalization_status=NormalizationStatus.NORMALIZED,
            ),
            FormulationFact(
                fact_id="FACT-CROSSLINKER-MISSING",
                document_id="DOC-SYNTHETIC",
                sample_id="S-WPU-E1",
                canonical_field_code="formulation.crosslinker",
                missing_reason=MissingReason.NOT_REPORTED,
            ),
        ],
        procedures=[
            SynthesisProcedure(
                procedure_id="PROC-1",
                document_id="DOC-SYNTHETIC",
                name="multi-step WPU synthesis",
                sample_ids=["S-WPU-E1"],
                steps=[procedure_step],
            )
        ],
        test_methods=[test_method],
        measurements=[measurement],
        derived_features=[
            DerivedFeature(
                feature_id="DER-NCOOH",
                document_id="DOC-SYNTHETIC",
                sample_id="S-WPU-E1",
                canonical_field_code="derived.nco_oh_ratio",
                normalized_value=1.58,
                value_basis=ValueBasis.EQUIVALENT,
                calculation_status=CalculationStatus.COMPUTED,
                formula_version="nco-oh-v1",
                input_fact_ids=["FACT-OH-EQUIVALENTS", "FACT-NCO-EQUIVALENTS"],
            )
        ],
        aggregate_statistics=[
            AggregateStatistic(
                statistic_id="AGG-MEAN-NCOOH",
                document_id="DOC-SYNTHETIC",
                canonical_field_code="aggregate.dataset.mean",
                target_field_code="derived.nco_oh_ratio",
                raw_value=1.52,
                normalized_value=1.52,
                population_description="synthetic supporting-information dataset",
                evidence_ids=["EV-AGG"],
            )
        ],
        model_metadata=[
            ModelMetadata(
                metadata_id="MODEL-RF-TREES",
                document_id="DOC-SYNTHETIC",
                model_family="random_forest",
                canonical_field_code="model.random_forest.n_estimators",
                raw_value=300,
                normalized_value=300,
                evidence_ids=["EV-MODEL"],
            )
        ],
        document_metadata_facts=[
            DocumentMetadataFact(
                fact_id="DOC-LEARNING-CURVE",
                document_id="DOC-SYNTHETIC",
                canonical_field_code="document.analysis.learning_curve",
                raw_value="Figure S2",
                normalized_value="Figure S2",
                evidence_ids=["EV-DOC"],
            )
        ],
        evidence_anchors=[
            formulation_evidence,
            step_evidence,
            method_evidence,
            measurement_evidence,
            aggregate_evidence,
            model_evidence,
            document_analysis_evidence,
        ],
    )


def test_registry_assigns_every_code_to_exactly_one_storage_category() -> None:
    assert PU_FIELD_REGISTRY
    assert len(PU_FIELD_REGISTRY) == len(set(PU_FIELD_REGISTRY))
    assert set(StorageCategory) == {field.storage_category for field in PU_FIELD_REGISTRY.values()}
    assert (
        PU_FIELD_REGISTRY["aggregate.dataset.mean"].storage_category
        == StorageCategory.AGGREGATE_STATISTIC
    )
    assert (
        PU_FIELD_REGISTRY["model.random_forest.n_estimators"].storage_category
        == StorageCategory.MODEL_METADATA
    )


def test_complete_stage1a_package_links_existing_hierarchy_and_evidence() -> None:
    package = _stage1a_package()

    assert package.samples[0].sample_id == package.formulation_facts[0].sample_id
    assert package.procedures[0].steps[0].applies_to_sample_ids == ["S-WPU-E1"]
    assert package.measurements[0].test_method_id == package.test_methods[0].test_method_id
    assert package.measurements[0].evidence_ids == ["EV-MEAS"]
    assert package.derived_features[0].fact_origin == FactOrigin.DERIVED
    assert package.formulation_facts[1].fact_origin == FactOrigin.SOURCE
    assert package.formulation_facts[-1].missing_reason == MissingReason.NOT_REPORTED
    assert len(package.aggregate_statistics) == 1
    assert len(package.measurements) == 1


def test_bilingual_fixtures_cover_required_stage1a_cases() -> None:
    english = (FIXTURE_ROOT / "synthetic_article_en.txt").read_text(encoding="utf-8")
    chinese = (FIXTURE_ROOT / "synthetic_patent_zh.md").read_text(encoding="utf-8")

    assert "180-degree dry peel" in english
    assert "mean,std,skewness,kurtosis" in english
    assert "n_estimators=300" in english
    assert "预聚、中和、加水分散和扩链" in chinese
    assert "ambiguous" in chinese
    assert "确定性 Python 计算值" in chinese


def test_ambiguous_sample_relation_is_explicit_and_does_not_inherit() -> None:
    base = _sample("S-EXAMPLE-A")
    ambiguous = _sample("S-EXAMPLE-B").model_copy(
        update={
            "base_sample_id": base.sample_id,
            "relation_type": SampleRelationType.PREPARED_SIMILARLY_TO,
            "inheritance_status": InheritanceStatus.UNRESOLVED,
            "relation_evidence_ids": ["EV-REL"],
            "relation_missing_reason": MissingReason.AMBIGUOUS,
        }
    )

    validated = Sample.model_validate(ambiguous.model_dump())

    assert validated.inheritance_status == InheritanceStatus.UNRESOLVED
    assert validated.explicit_changes == []


def test_reported_and_derived_nco_oh_cannot_be_confused() -> None:
    package = _stage1a_package()

    assert package.formulation_facts[1].canonical_field_code.endswith(".reported")
    assert package.derived_features[0].canonical_field_code == "derived.nco_oh_ratio"
    with pytest.raises(ValidationError):
        Measurement(
            measurement_id="BAD-AGG-AS-MEASUREMENT",
            document_id="DOC-SYNTHETIC",
            sample_id="S-WPU-E1",
            test_method_id="TM-PEEL-1",
            property_name="dataset mean",
            canonical_property_code="aggregate.dataset.mean",
            raw_value=1.52,
            measurement_scope="sample",
            evidence=_anchor("EV-BAD", "mean=1.52", 1),
            evidence_ids=["EV-BAD"],
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )


def test_not_computable_and_na_value_contracts() -> None:
    feature = DerivedFeature(
        feature_id="DER-NOT-COMPUTABLE",
        document_id="DOC-SYNTHETIC",
        sample_id="S-WPU-E1",
        canonical_field_code="derived.theoretical_solids",
        calculation_status=CalculationStatus.NOT_COMPUTABLE,
        formula_version="theoretical-solids-v1",
        missing_reason=MissingReason.NOT_REPORTED,
    )

    assert feature.normalized_value is None
    with pytest.raises(ValidationError, match="N/A-like"):
        FormulationFact(
            fact_id="BAD-NA",
            document_id="DOC-SYNTHETIC",
            sample_id="S-WPU-E1",
            canonical_field_code="formulation.polyol",
            raw_value="N/A",
            evidence_ids=["EV-FORM"],
        )


def test_accepted_measurement_requires_sample_and_test_method_associations() -> None:
    with pytest.raises(ValidationError, match="sample_id and test_method_id"):
        Measurement(
            measurement_id="MEAS-INVALID",
            document_id="DOC-SYNTHETIC",
            sample_id="S-WPU-E1",
            property_name="dry peel",
            raw_value=4.2,
            measurement_scope="sample",
            evidence=_anchor("EV-MEAS", "dry peel 4.2 N/15 mm", 1),
            review_state=ReviewState.APPROVED,
            human_review_status=HumanReviewState.APPROVED,
            data_release_status=DataReleaseState.EXCLUDED,
        )


def test_aggregate_and_model_metadata_reject_sample_measurement_shape() -> None:
    with pytest.raises(ValidationError):
        AggregateStatistic.model_validate(
            {
                "statistic_id": "AGG-BAD",
                "document_id": "DOC-SYNTHETIC",
                "sample_id": "S-WPU-E1",
                "canonical_field_code": "aggregate.dataset.mean",
                "target_field_code": "dispersion.viscosity",
                "raw_value": 100,
                "evidence_ids": ["EV-AGG"],
            }
        )


def test_cas_and_smiles_require_verified_dictionary_or_approved_source() -> None:
    with pytest.raises(ValidationError, match="verified dictionary"):
        VerifiedChemicalIdentity(cas_number="4098-71-9")

    identity = VerifiedChemicalIdentity(
        cas_number="4098-71-9",
        smiles="verified-placeholder",
        verified=True,
        verification_source="approved-material-dictionary-v1",
    )
    assert identity.verified


def test_legacy_document_package_with_nullable_test_method_remains_readable() -> None:
    payload = {
        "package_id": "PKG-LEGACY-MEASUREMENT",
        "root_dir": ".",
        "document": {
            "document_id": "DOC-LEGACY",
            "filename": "legacy.pdf",
            "source_path": "legacy.pdf",
            "sha256": "0" * 64,
            "language": "en",
            "document_type": "journal_article",
            "page_count": 1,
        },
        "measurements": [
            {
                "measurement_id": "MEAS-LEGACY",
                "document_id": "DOC-LEGACY",
                "sample_id": "S-LEGACY",
                "test_method_id": None,
                "property_name": "legacy property",
                "raw_value": 1.0,
                "measurement_scope": "sample",
                "evidence": {
                    "document_id": "DOC-LEGACY",
                    "pdf_page_index": 0,
                    "evidence_method": "legacy",
                },
            }
        ],
    }

    package = DocumentPackage.model_validate(payload)

    assert package.measurements[0].test_method_id is None
    assert package.formulation_facts == []
