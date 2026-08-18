"""Stage 3C normalization, slash disposition, and DerivedFeature tests."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import pytest

from backend.core.config import Settings
from backend.domain.literature_stage3c import (
    SlashClassification,
    SlashDispositionStatus,
    UncertaintyMergeDisposition,
)
from backend.domain.pu_literature_fields import PU_FIELD_DICTIONARY_VERSION
from backend.domain.unified_extraction_schemas import (
    PU_SEMANTIC_SCHEMA_VERSION,
    CalculationStatus,
    CanonicalEvidenceLocator,
    Document,
    DocumentPackage,
    EvidenceAnchor,
    EvidenceLocatorType,
    FormulationFact,
    Measurement,
    MissingReason,
    NormalizationStatus,
    ProcedureOperation,
    ProcedureStep,
    Sample,
    SynthesisProcedure,
    TestMethod,
    ValueBasis,
    canonical_document_package_payload,
    document_package_from_canonical_payload,
)
from backend.services.literature.stage3c_derived import (
    compute_hard_segment_fraction,
    compute_nco_oh_ratio,
    compute_process_tr_views,
)
from backend.services.literature.stage3c_measurement_dedupe import (
    audit_and_dedupe_measurements,
    uncertainty_standalone_ids,
)
from backend.services.literature.stage3c_pipeline import (
    Stage3CBlockedError,
    Stage3CPipelineService,
)
from backend.services.literature.stage3c_slash import (
    apply_slash_dispositions,
    classify_slash_deterministic,
    parse_slash_value,
)
from backend.services.literature.stage3c_units import convert_unit

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _anchor(evidence_id: str = "EV-1") -> EvidenceAnchor:
    return EvidenceAnchor(
        evidence_id=evidence_id,
        document_id="DOC-1",
        pdf_page_index=0,
        source_quote="evidence",
        evidence_method="test",
        canonical_locator=CanonicalEvidenceLocator(
            locator_type=EvidenceLocatorType.LOGICAL_LINE,
            line_start=1,
            line_end=1,
            source_checksum="a" * 64,
            parse_method="test",
        ),
    )


def _measurement(
    *,
    measurement_id: str,
    raw_value: float | str,
    uncertainty: float | None = None,
    sample_id: str = "SMP-1",
    method_id: str = "TM-1",
    prop: str = "mechanical.tensile_strength",
) -> Measurement:
    return Measurement(
        measurement_id=measurement_id,
        document_id="DOC-1",
        sample_id=sample_id,
        test_method_id=method_id,
        property_name="tensile",
        raw_value=raw_value,
        raw_unit="MPa",
        uncertainty=uncertainty,
        statistic=None,
        measurement_scope="sample",
        evidence=_anchor(),
        evidence_ids=["EV-1"],
        canonical_property_code=prop,
        normalization_status=NormalizationStatus.NOT_REQUESTED,
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )


def test_plus_minus_scalar_pair_merges_to_one_measurement() -> None:
    measurements = [
        _measurement(measurement_id="M-SCALAR", raw_value=32.0),
        _measurement(
            measurement_id="M-PM", raw_value="32 ± 0.2", uncertainty=0.2
        ),
    ]
    kept, audits = audit_and_dedupe_measurements(
        document_id="DOC-1", measurements=measurements
    )
    assert len(kept) == 1
    assert kept[0].raw_value == "32 ± 0.2"
    assert kept[0].uncertainty == 0.2
    assert kept[0].statistic is None
    assert audits[0].disposition == UncertaintyMergeDisposition.MERGE_INTO_PLUS_MINUS
    assert uncertainty_standalone_ids(kept) == []


def test_uncertainty_never_standalone_measurement() -> None:
    kept, _ = audit_and_dedupe_measurements(
        document_id="DOC-1",
        measurements=[
            _measurement(measurement_id="M-BAD", raw_value="± 0.2"),
            _measurement(measurement_id="M-OK", raw_value="5 ± 0.1", uncertainty=0.1),
        ],
    )
    assert all(
        not (isinstance(m.raw_value, str) and m.raw_value.strip().startswith("±"))
        for m in kept
    )


def test_unit_conversion_decimal() -> None:
    c_to_k = convert_unit(raw_value="25", raw_unit="°C", target_unit="K")
    assert c_to_k.ok
    assert c_to_k.normalized_value == Decimal("298.15")
    pct = convert_unit(raw_value="50", raw_unit="%", target_unit="fraction")
    assert pct.normalized_value == Decimal("0.5")
    bad = convert_unit(raw_value="1", raw_unit="mol", target_unit="g")
    assert not bad.ok


def test_percent_value_basis_families_are_not_interconverted() -> None:
    assert not convert_unit(
        raw_value="45", raw_unit="wt%", target_unit="fraction"
    ).ok
    assert not convert_unit(
        raw_value="45", raw_unit="mol%", target_unit="fraction"
    ).ok
    assert not convert_unit(
        raw_value="45", raw_unit="mol%", target_unit="wt%"
    ).ok
    mass_identity = convert_unit(
        raw_value="45", raw_unit="wt%", target_unit="mass %"
    )
    assert mass_identity.ok
    assert mass_identity.identity
    molar_identity = convert_unit(
        raw_value="45", raw_unit="mol%", target_unit="mole %"
    )
    assert molar_identity.ok
    assert molar_identity.identity


def test_slash_eda_mla_split() -> None:
    assert parse_slash_value("0.011/0.003") == (0.011, 0.003)
    row = {
        "candidate_id": "C1",
        "raw_payload": {
            "material_name_raw": "EDA/MLA",
            "raw_value": "0.011/0.003",
            "raw_unit": "mole ratio",
            "canonical_field_code": "formulation.chain_extender",
            "evidence_ids": ["EV-1"],
        },
        "evidence_ids": ["EV-1"],
        "resolved_sample_id": "SMP-1",
    }
    proposal = classify_slash_deterministic(row)
    assert proposal.classification == SlashClassification.PAIRED_MOLE_RATIO_COMPONENTS
    assert proposal.accept_split
    dispositions, facts = apply_slash_dispositions(
        document_id="DOC-1",
        rows=[row],
        proposals=[proposal],
        sample_code_to_id={"wbpu/mla-1": "SMP-1"},
    )
    assert dispositions[0].status == SlashDispositionStatus.SPLIT_PROMOTED
    assert len(facts) == 2
    assert {f.material_name_raw for f in facts} == {"EDA", "MLA"}


def test_cross_pack_ambiguous_stays_quarantined() -> None:
    row = {
        "candidate_id": "C-AMB",
        "stage3b_disposition": "cross_pack_ambiguous",
        "raw_payload": {
            "material_name_raw": "DMPA",
            "raw_value": 0.054,
            "evidence_ids": ["EV-1"],
        },
        "evidence_ids": ["EV-1"],
        "issue_codes": ["cross_pack_resolution_required"],
    }
    dispositions, facts = apply_slash_dispositions(
        document_id="DOC-1",
        rows=[row],
        proposals=[],
        sample_code_to_id={},
    )
    assert not facts
    assert dispositions[0].status == SlashDispositionStatus.QUARANTINED


def test_nco_oh_not_computable_without_equivalents() -> None:
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="WPU-A",
        normalized_sample_code="wpu-a",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    facts = [
        FormulationFact(
            fact_id="F1",
            document_id="DOC-1",
            sample_id="SMP-1",
            canonical_field_code="formulation.polyol",
            raw_value=1.0,
            raw_unit="mole ratio",
            value_basis=ValueBasis.MOLAR,
            evidence_ids=["EV-1"],
        )
    ]
    feature = compute_nco_oh_ratio(document_id="DOC-1", sample=sample, facts=facts)
    assert feature.calculation_status == CalculationStatus.NOT_COMPUTABLE
    assert feature.missing_reason == MissingReason.NOT_REPORTED


def test_hard_segment_not_computable_without_mass() -> None:
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="WPU-A",
        normalized_sample_code="wpu-a",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    feature = compute_hard_segment_fraction(
        document_id="DOC-1", sample=sample, facts=[]
    )
    assert feature.calculation_status == CalculationStatus.NOT_COMPUTABLE


def test_tr_excludes_unresolved_and_uses_ordered_steps() -> None:
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="WPU-A",
        normalized_sample_code="wpu-a",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    steps = [
        ProcedureStep(
            step_id="STEP-1",
            procedure_id="PROC-1",
            sequence=1,
            action="prepolymerize",
            evidence=_anchor(),
            evidence_ids=["EV-1"],
            operation=ProcedureOperation.OTHER,
            canonical_field_code="process.synthesis_prepolymerization",
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        ),
        ProcedureStep(
            step_id="STEP-2",
            procedure_id="PROC-1",
            sequence=2,
            action="neutralize",
            evidence=_anchor(),
            evidence_ids=["EV-1"],
            operation=ProcedureOperation.NEUTRALIZE,
            canonical_field_code="process.neutralization",
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        ),
        ProcedureStep(
            step_id="STEP-3",
            procedure_id="PROC-1",
            sequence=3,
            action="disperse",
            evidence=_anchor(),
            evidence_ids=["EV-1"],
            operation=ProcedureOperation.DISPERSE,
            canonical_field_code="process.dispersion",
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        ),
    ]
    features = compute_process_tr_views(
        document_id="DOC-1",
        sample=sample,
        steps=steps,
        unresolved_procedure_candidate_ids={"CAND-PROC-UNMAPPED"},
    )
    assert len(features) == 3
    assert all(f.calculation_status == CalculationStatus.COMPUTED for f in features)
    assert features[0].normalized_value == "prepolymerize"


def test_tr_requires_explicit_or_procedure_level_sample_applicability() -> None:
    sample = Sample(
        sample_id="SMP-1",
        document_id="DOC-1",
        sample_code="WPU-A",
        normalized_sample_code="wpu-a",
        creation_basis="exact_sample_code",
        identity_evidence_ids=["EV-1"],
        evidence=[_anchor()],
        schema_version=PU_SEMANTIC_SCHEMA_VERSION,
        field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
    )
    steps = [
        ProcedureStep(
            step_id=f"STEP-{index}",
            procedure_id="PROC-1",
            sequence=index,
            action=f"action-{index}",
            evidence=_anchor(),
            evidence_ids=["EV-1"],
            operation=ProcedureOperation.OTHER,
            canonical_field_code="process.synthesis_prepolymerization",
            schema_version=PU_SEMANTIC_SCHEMA_VERSION,
            field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
        )
        for index in range(1, 4)
    ]
    excluded = compute_process_tr_views(
        document_id="DOC-1",
        sample=sample,
        steps=steps,
        unresolved_procedure_candidate_ids=set(),
        procedure_sample_ids_by_id={"PROC-1": {"SMP-OTHER"}},
    )
    assert all(
        feature.calculation_status == CalculationStatus.NOT_COMPUTABLE
        for feature in excluded
    )

    inherited = compute_process_tr_views(
        document_id="DOC-1",
        sample=sample,
        steps=steps,
        unresolved_procedure_candidate_ids=set(),
        procedure_sample_ids_by_id={"PROC-1": {"SMP-1"}},
    )
    assert all(
        feature.calculation_status == CalculationStatus.COMPUTED
        for feature in inherited
    )
    assert all(
        "procedure_sample_inheritance:PROC-1" in feature.calculation_warnings
        for feature in inherited
    )


def test_raw_source_unchanged_after_normalization_copy() -> None:
    fact = FormulationFact(
        fact_id="F1",
        document_id="DOC-1",
        sample_id="SMP-1",
        canonical_field_code="formulation.polyol",
        raw_value=1.0,
        raw_unit="mole ratio",
        value_basis=ValueBasis.MOLAR,
        evidence_ids=["EV-1"],
    )
    updated = fact.model_copy(
        update={
            "normalized_value": 1.0,
            "normalized_unit": "mole ratio",
            "normalization_status": NormalizationStatus.NORMALIZED,
            "raw_value": fact.raw_value,
            "raw_unit": fact.raw_unit,
        }
    )
    assert updated.raw_value == 1.0
    assert updated.raw_unit == "mole ratio"


def test_package_round_trip_with_derived() -> None:
    package = DocumentPackage(
        package_id="PKG-1",
        root_dir=Path("."),
        document=Document(
            document_id="DOC-1",
            filename="x.pdf",
            source_path="x.pdf",
            sha256="b" * 64,
            language="en",
            document_type="journal_article",
            page_count=1,
        ),
        samples=[
            Sample(
                sample_id="SMP-1",
                document_id="DOC-1",
                sample_code="WPU-A",
                normalized_sample_code="wpu-a",
                creation_basis="exact_sample_code",
                identity_evidence_ids=["EV-1"],
                evidence=[_anchor()],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        test_methods=[
            TestMethod(
                test_method_id="TM-1",
                document_id="DOC-1",
                property_name="tensile",
                canonical_property_code="mechanical.tensile_strength",
                evidence=[_anchor()],
                evidence_ids=["EV-1"],
                schema_version=PU_SEMANTIC_SCHEMA_VERSION,
                field_dictionary_version=PU_FIELD_DICTIONARY_VERSION,
            )
        ],
        measurements=[
            _measurement(measurement_id="M1", raw_value="32 ± 0.2", uncertainty=0.2)
        ],
        procedures=[
            SynthesisProcedure(
                procedure_id="PROC-1",
                document_id="DOC-1",
                name="proc",
                sample_ids=["SMP-1"],
                steps=[],
            )
        ],
        evidence_anchors=[_anchor()],
    )
    first = canonical_document_package_payload(package)
    restored = document_package_from_canonical_payload(first)
    assert canonical_document_package_payload(restored) == first


def test_real_mode_blocked_without_budget(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        project_root=PROJECT_ROOT,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_stage3c_root=tmp_path / "stage3c",
    )
    with pytest.raises(Stage3CBlockedError):
        Stage3CPipelineService(settings).run(
            document_id="DOC-X",
            mode="real",
            allow_real_api=False,
            budget=None,
            stage3b_dir=tmp_path / "missing",
        )


def test_mock_local_pilot_against_stage3b_artifacts(tmp_path: Path) -> None:
    """Consume the real Stage 3B pilot package in mock-local mode (no API)."""

    stage3b = (
        PROJECT_ROOT
        / "data/real_data/literature/05_stage3b/documents/real/LIT-1424950D5CED"
    )
    stage3a = (
        PROJECT_ROOT
        / "data/real_data/literature/04_stage3a/documents/real/LIT-1424950D5CED"
    )
    if not (stage3b / "resolved_document_package.json").is_file():
        pytest.skip("Stage 3B pilot artifacts unavailable")

    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage3a_root=tmp_path / "stage3a",
        literature_v2_stage3c_root=tmp_path / "stage3c",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "routing-usage.csv",
    )
    # Point pipeline at real artifact dirs via explicit args.
    service = Stage3CPipelineService(settings)
    first = service.run(
        document_id="LIT-1424950D5CED",
        mode="mock-local",
        resume=False,
        stage3b_dir=stage3b,
        stage3a_dir=stage3a,
    )
    assert first.report.status == "normalized"
    assert first.usage.real_provider_calls == 0
    assert first.usage.provider_calls == 0
    assert first.report.measurement_count_before_dedupe == 30
    assert first.report.measurement_count_after_dedupe == 15
    assert first.report.plus_minus_pairs_merged == 15
    assert first.package is not None
    assert len(first.package.measurements) == 15
    assert all(
        isinstance(m.raw_value, str) and "±" in m.raw_value
        for m in first.package.measurements
    )
    assert all(m.statistic is None for m in first.package.measurements)
    # 5 slash splits → +10 facts on top of 39 source facts
    assert len(first.package.formulation_facts) == 49
    assert first.report.slash_dispositions
    assert "CAND-FORM-81A71E63FC8E4921" in first.report.slash_dispositions
    assert (
        first.report.slash_dispositions["CAND-FORM-81A71E63FC8E4921"]
        == SlashDispositionStatus.QUARANTINED.value
    )
    assert first.report.derived_feature_counts["not_computable"] >= 1
    assert first.report.patent_inheritance_status == (
        "patent_inheritance_real_pilot_pending"
    )

    second = service.run(
        document_id="LIT-1424950D5CED",
        mode="mock-local",
        resume=True,
        stage3b_dir=stage3b,
        stage3a_dir=stage3a,
    )
    assert second.resumed is True
    assert second.usage.provider_calls == 0
