"""Map synthetic source records into normalized database entities."""

from datetime import date

from sqlmodel import Session

from backend.domain.models import (
    CharacterizationResult,
    Experiment,
    FormulationComponent,
    ProcessConditions,
    ProvenanceRecord,
)
from backend.repositories.experiment_repository import (
    ExperimentBundle,
    ExperimentRepository,
)
from backend.services.demo_data import DemoExperiment, normalize_demo_measurement


def build_demo_bundle(record: DemoExperiment) -> ExperimentBundle:
    """Convert one flat synthetic source row into normalized tables."""

    solid_mass = record.solid_content_pct

    def component(
        name: str,
        role: str,
        mass_g: float,
        *,
        equivalent_weight: float | None = None,
        functional_group: str | None = None,
    ) -> FormulationComponent:
        solids_mass = 0.0 if role == "water" else mass_g
        return FormulationComponent(
            experiment_id=record.experiment_id,
            component_name=name,
            component_role=role,
            mass_g=mass_g,
            solids_mass_g=solids_mass,
            wt_pct_total=mass_g,
            wt_pct_solids=solids_mass / solid_mass * 100 if solid_mass else None,
            equivalent_weight=equivalent_weight,
            functional_group=functional_group,
        )

    components = [
        component(
            record.polyol_name,
            "polyol",
            record.polyol_mass_g,
            equivalent_weight=1000.0,
            functional_group="OH",
        ),
        component(
            record.diisocyanate_name,
            "diisocyanate",
            record.diisocyanate_mass_g,
            equivalent_weight=111.1 if record.diisocyanate_name == "IPDI" else 131.2,
            functional_group="NCO",
        ),
        component(
            "DMPA",
            "internal_emulsifier",
            record.dmpa_mass_g,
            equivalent_weight=67.1,
            functional_group="OH",
        ),
        component(
            "BDO",
            "chain_extender",
            record.chain_extender_mass_g,
            equivalent_weight=45.1,
            functional_group="OH",
        ),
        component(
            "TEA",
            "neutralizer",
            record.neutralizer_mass_g,
            equivalent_weight=101.2,
        ),
        component("Deionized water", "water", record.water_mass_g),
    ]

    experiment = Experiment(
        experiment_id=record.experiment_id,
        experiment_date=date.fromisoformat(record.experiment_date),
        formulation_family=record.formulation_family,
        substrate_a=record.substrate_a,
        substrate_b=record.substrate_b,
        operator=record.operator,
        source_type="synthetic",
        source_id="demo_experiments.csv",
        notes=record.notes,
        data_quality_status=record.data_quality_status,
    )
    process = ProcessConditions(
        experiment_id=record.experiment_id,
        nco_oh_ratio=record.nco_oh_ratio,
        prepolymer_temperature_c=record.prepolymer_temperature_c,
        neutralization_degree_pct=record.neutralization_degree_pct,
        dispersion_speed_rpm=record.dispersion_speed_rpm,
        drying_temperature_c=record.drying_temperature_c,
        activation_temperature_c=record.activation_temperature_c,
        bonding_pressure_mpa=record.bonding_pressure_mpa,
        conditioning_time_h=24.0,
    )
    results = CharacterizationResult(
        experiment_id=record.experiment_id,
        solid_content_pct=record.solid_content_pct,
        ph=record.ph,
        viscosity_mpas=normalize_demo_measurement(
            record.viscosity_value,
            record.viscosity_unit,
            "viscosity_mpas",
        ),
        viscosity_temperature_c=25.0,
        dry_peel_n_15mm=normalize_demo_measurement(
            record.dry_peel_value,
            record.dry_peel_unit,
            "dry_peel_n_15mm",
        ),
        wet_peel_n_15mm=normalize_demo_measurement(
            record.wet_peel_value,
            record.wet_peel_unit,
            "wet_peel_n_15mm",
        ),
        failure_mode=record.failure_mode,
        test_standard="Synthetic demo method",
        replicate_count=record.replicate_count,
        standard_deviation=record.standard_deviation,
    )
    provenance = ProvenanceRecord(
        record_id=f"PROV-{record.experiment_id}",
        experiment_id=record.experiment_id,
        source_document="demo_experiments.csv",
        source_text="Deterministically generated synthetic record.",
        extraction_method="synthetic_generator",
        extraction_confidence=1.0,
        reviewed_by=None,
    )
    return ExperimentBundle(
        experiment=experiment,
        components=components,
        process_conditions=process,
        characterization_results=results,
        provenance=provenance,
    )


def seed_demo_experiments(
    session: Session,
    records: list[DemoExperiment],
) -> tuple[int, int]:
    """Insert missing synthetic experiments and preserve existing records."""

    repository = ExperimentRepository(session)
    inserted = 0
    skipped = 0
    for record in records:
        if repository.exists(record.experiment_id):
            skipped += 1
            continue
        repository.add(build_demo_bundle(record))
        inserted += 1
    return inserted, skipped
