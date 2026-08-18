"""Deterministic DerivedFeature builders for Stage 3C."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal

from backend.domain.unified_extraction_schemas import (
    CalculationStatus,
    DerivedFeature,
    FormulationFact,
    MissingReason,
    ProcedureStep,
    Sample,
    ValueBasis,
)
from backend.services.literature.stage3b_validation import stable_id
from backend.services.literature.stage3c_units import _dec

NCO_OH_FORMULA = "nco-oh-v1"
HARD_SEGMENT_FORMULA = "hard-segment-mass-fraction-v1"
THEORETICAL_SOLIDS_FORMULA = "theoretical-solids-v1"
PROCESS_TR_FORMULA = "process-tr-view-v1"

_HARD_SEGMENT_FIELDS = {
    "formulation.diisocyanate_polyisocyanate",
    "formulation.chain_extender",
    "formulation.internal_emulsifier",
    "formulation.neutralizer",
}
_SOFT_SEGMENT_FIELDS = {"formulation.polyol"}


def _not_computable(
    *,
    document_id: str,
    sample_id: str,
    code: str,
    formula: str,
    reason: MissingReason,
    warnings: list[str] | None = None,
    input_fact_ids: list[str] | None = None,
    input_procedure_step_ids: list[str] | None = None,
) -> DerivedFeature:
    return DerivedFeature(
        feature_id=stable_id("DER", document_id, sample_id, code, formula),
        document_id=document_id,
        sample_id=sample_id,
        canonical_field_code=code,
        calculation_status=CalculationStatus.NOT_COMPUTABLE,
        formula_version=formula,
        missing_reason=reason,
        calculation_warnings=warnings or [],
        input_fact_ids=input_fact_ids or [],
        input_procedure_step_ids=input_procedure_step_ids or [],
    )


def compute_nco_oh_ratio(
    *,
    document_id: str,
    sample: Sample,
    facts: Iterable[FormulationFact],
) -> DerivedFeature:
    sample_facts = [f for f in facts if f.sample_id == sample.sample_id]
    oh = [
        f
        for f in sample_facts
        if f.value_basis == ValueBasis.EQUIVALENT
        and f.canonical_field_code == "formulation.polyol"
        and f.raw_value is not None
    ]
    nco = [
        f
        for f in sample_facts
        if f.value_basis == ValueBasis.EQUIVALENT
        and f.canonical_field_code == "formulation.diisocyanate_polyisocyanate"
        and f.raw_value is not None
    ]
    if not oh or not nco:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.nco_oh_ratio",
            formula=NCO_OH_FORMULA,
            reason=MissingReason.NOT_REPORTED,
            warnings=["missing_equivalent_nco_or_oh_inputs"],
            input_fact_ids=[f.fact_id for f in [*oh, *nco]],
        )
    oh_eq = _dec(oh[0].normalized_value if oh[0].normalized_value is not None else oh[0].raw_value)
    nco_eq = _dec(
        nco[0].normalized_value if nco[0].normalized_value is not None else nco[0].raw_value
    )
    if oh_eq is None or nco_eq is None or oh_eq == 0:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.nco_oh_ratio",
            formula=NCO_OH_FORMULA,
            reason=MissingReason.PARSE_FAILED,
            input_fact_ids=[oh[0].fact_id, nco[0].fact_id],
        )
    ratio = nco_eq / oh_eq
    return DerivedFeature(
        feature_id=stable_id("DER", document_id, sample.sample_id, "nco_oh"),
        document_id=document_id,
        sample_id=sample.sample_id,
        canonical_field_code="derived.nco_oh_ratio",
        normalized_value=float(ratio),
        value_basis=ValueBasis.EQUIVALENT,
        calculation_status=CalculationStatus.COMPUTED,
        formula_version=NCO_OH_FORMULA,
        input_fact_ids=[oh[0].fact_id, nco[0].fact_id],
    )


def compute_hard_segment_fraction(
    *,
    document_id: str,
    sample: Sample,
    facts: Iterable[FormulationFact],
) -> DerivedFeature:
    sample_facts = [
        f
        for f in facts
        if f.sample_id == sample.sample_id and f.value_basis == ValueBasis.MASS
    ]
    hard = [
        f
        for f in sample_facts
        if f.canonical_field_code in _HARD_SEGMENT_FIELDS and f.raw_value is not None
    ]
    soft = [
        f
        for f in sample_facts
        if f.canonical_field_code in _SOFT_SEGMENT_FIELDS and f.raw_value is not None
    ]
    if not hard or not soft:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.hard_segment_fraction",
            formula=HARD_SEGMENT_FORMULA,
            reason=MissingReason.NOT_REPORTED,
            warnings=["missing_mass_basis_hard_or_soft_segment_inputs"],
            input_fact_ids=[f.fact_id for f in [*hard, *soft]],
        )
    hard_mass = sum((_dec(f.raw_value) or Decimal(0)) for f in hard)
    soft_mass = sum((_dec(f.raw_value) or Decimal(0)) for f in soft)
    total = hard_mass + soft_mass
    if total <= 0:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.hard_segment_fraction",
            formula=HARD_SEGMENT_FORMULA,
            reason=MissingReason.PARSE_FAILED,
            input_fact_ids=[f.fact_id for f in [*hard, *soft]],
        )
    return DerivedFeature(
        feature_id=stable_id("DER", document_id, sample.sample_id, "hs"),
        document_id=document_id,
        sample_id=sample.sample_id,
        canonical_field_code="derived.hard_segment_fraction",
        normalized_value=float(hard_mass / total),
        normalized_unit="fraction",
        value_basis=ValueBasis.MASS,
        calculation_status=CalculationStatus.COMPUTED,
        formula_version=HARD_SEGMENT_FORMULA,
        input_fact_ids=[f.fact_id for f in [*hard, *soft]],
    )


def compute_theoretical_solids(
    *,
    document_id: str,
    sample: Sample,
    facts: Iterable[FormulationFact],
) -> DerivedFeature:
    sample_facts = [f for f in facts if f.sample_id == sample.sample_id]
    solids_parts = [
        f
        for f in sample_facts
        if f.value_basis in {ValueBasis.MASS, ValueBasis.SOLIDS}
        and f.canonical_field_code
        in {
            "formulation.polyol",
            "formulation.diisocyanate_polyisocyanate",
            "formulation.chain_extender",
            "formulation.internal_emulsifier",
            "formulation.neutralizer",
        }
        and f.raw_value is not None
    ]
    water = [
        f
        for f in sample_facts
        if f.canonical_field_code == "formulation.water_dispersion_medium"
        and f.raw_value is not None
    ]
    if not solids_parts or not water:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.theoretical_solids",
            formula=THEORETICAL_SOLIDS_FORMULA,
            reason=MissingReason.NOT_REPORTED,
            warnings=["missing_mass_solids_or_water_inputs"],
            input_fact_ids=[f.fact_id for f in [*solids_parts, *water]],
        )
    solid_mass = Decimal(0)
    for fact in solids_parts:
        solid_mass += _dec(fact.raw_value) or Decimal(0)
    water_mass = Decimal(0)
    for fact in water:
        water_mass += _dec(fact.raw_value) or Decimal(0)
    total = solid_mass + water_mass
    if total <= 0:
        return _not_computable(
            document_id=document_id,
            sample_id=sample.sample_id,
            code="derived.theoretical_solids",
            formula=THEORETICAL_SOLIDS_FORMULA,
            reason=MissingReason.PARSE_FAILED,
            input_fact_ids=[f.fact_id for f in [*solids_parts, *water]],
        )
    percent = (solid_mass / total) * Decimal("100")
    return DerivedFeature(
        feature_id=stable_id("DER", document_id, sample.sample_id, "solids"),
        document_id=document_id,
        sample_id=sample.sample_id,
        canonical_field_code="derived.theoretical_solids",
        normalized_value=float(percent),
        normalized_unit="%",
        value_basis=ValueBasis.MASS,
        calculation_status=CalculationStatus.COMPUTED,
        formula_version=THEORETICAL_SOLIDS_FORMULA,
        input_fact_ids=[f.fact_id for f in [*solids_parts, *water]],
    )


def compute_process_tr_views(
    *,
    document_id: str,
    sample: Sample,
    steps: list[ProcedureStep],
    unresolved_procedure_candidate_ids: set[str],
    procedure_sample_ids_by_id: dict[str, set[str]] | None = None,
) -> list[DerivedFeature]:
    """Build Tr1/Tr2/Tr3 ordered views from validated ProcedureSteps only."""

    def applies_to_sample(step: ProcedureStep) -> bool:
        if procedure_sample_ids_by_id is None:
            return True
        if step.applies_to_sample_ids:
            return sample.sample_id in step.applies_to_sample_ids
        return sample.sample_id in procedure_sample_ids_by_id.get(
            step.procedure_id, set()
        )

    usable = [
        step
        for step in sorted(steps, key=lambda s: s.sequence)
        if not any(
            token in unresolved_procedure_candidate_ids
            for token in [step.step_id, *(step.evidence_ids or [])]
        )
        # Exclude steps that were never promoted from Stage 3B unresolved candidates.
        and not step.step_id.startswith("STEP-UNRES")
        # A process view is valid only when the step applies explicitly to the
        # sample or inherits applicability from its enclosing procedure.
        and applies_to_sample(step)
    ]
    # Also filter by lineage hint in calculation warnings path: steps linked via
    # unresolved Stage 3B candidates are identified by caller passing empty usable set.
    codes = [
        ("derived.process.tr1", 0),
        ("derived.process.tr2", 1),
        ("derived.process.tr3", 2),
    ]
    features: list[DerivedFeature] = []
    if len(usable) < 1:
        for code, _ in codes:
            features.append(
                _not_computable(
                    document_id=document_id,
                    sample_id=sample.sample_id,
                    code=code,
                    formula=PROCESS_TR_FORMULA,
                    reason=MissingReason.NOT_REPORTED,
                    warnings=["no_validated_ordered_procedure_steps"],
                )
            )
        return features

    for code, index in codes:
        if index >= len(usable):
            features.append(
                _not_computable(
                    document_id=document_id,
                    sample_id=sample.sample_id,
                    code=code,
                    formula=PROCESS_TR_FORMULA,
                    reason=MissingReason.NOT_REPORTED,
                    warnings=["insufficient_ordered_procedure_steps"],
                    input_procedure_step_ids=[s.step_id for s in usable],
                )
            )
            continue
        step = usable[index]
        applicability_warning = (
            "explicit_step_sample_applicability"
            if step.applies_to_sample_ids
            else f"procedure_sample_inheritance:{step.procedure_id}"
        )
        features.append(
            DerivedFeature(
                feature_id=stable_id("DER", document_id, sample.sample_id, code),
                document_id=document_id,
                sample_id=sample.sample_id,
                canonical_field_code=code,
                normalized_value=step.action,
                calculation_status=CalculationStatus.COMPUTED,
                formula_version=PROCESS_TR_FORMULA,
                input_procedure_step_ids=[step.step_id],
                calculation_warnings=[
                    "ordered_procedure_view_only",
                    "unresolved_stage3b_procedures_excluded",
                    applicability_warning,
                ],
            )
        )
    return features


def compute_all_derived_features(
    *,
    document_id: str,
    samples: list[Sample],
    facts: list[FormulationFact],
    steps: list[ProcedureStep],
    unresolved_procedure_candidate_ids: set[str],
    procedure_sample_ids_by_id: dict[str, set[str]] | None = None,
) -> list[DerivedFeature]:
    features: list[DerivedFeature] = []
    for sample in samples:
        features.append(
            compute_nco_oh_ratio(document_id=document_id, sample=sample, facts=facts)
        )
        features.append(
            compute_hard_segment_fraction(
                document_id=document_id, sample=sample, facts=facts
            )
        )
        features.append(
            compute_theoretical_solids(
                document_id=document_id, sample=sample, facts=facts
            )
        )
        features.extend(
            compute_process_tr_views(
                document_id=document_id,
                sample=sample,
                steps=steps,
                unresolved_procedure_candidate_ids=unresolved_procedure_candidate_ids,
                procedure_sample_ids_by_id=procedure_sample_ids_by_id,
            )
        )
    return features
