"""Deterministic synthetic data for pipeline demonstrations."""

import csv
import random
from dataclasses import asdict, dataclass, replace
from datetime import date, timedelta
from pathlib import Path

DEMO_SEED = 20250719
DEMO_EXPERIMENT_COUNT = 180


@dataclass(slots=True)
class DemoExperiment:
    """Flat source record written to the demonstration CSV."""

    experiment_id: str
    experiment_date: str
    formulation_family: str
    substrate_a: str
    substrate_b: str
    operator: str
    polyol_name: str
    polyol_mass_g: float
    diisocyanate_name: str
    diisocyanate_mass_g: float
    dmpa_mass_g: float
    chain_extender_mass_g: float
    neutralizer_mass_g: float
    water_mass_g: float
    nco_oh_ratio: float
    neutralization_degree_pct: float
    prepolymer_temperature_c: float
    dispersion_speed_rpm: float
    drying_temperature_c: float
    activation_temperature_c: float
    bonding_pressure_mpa: float
    solid_content_pct: float
    ph: float
    viscosity_value: float | None
    viscosity_unit: str
    dry_peel_value: float | None
    dry_peel_unit: str
    wet_peel_value: float | None
    wet_peel_unit: str
    failure_mode: str
    replicate_count: int
    standard_deviation: float | None
    data_quality_status: str
    notes: str


def generate_demo_experiments(
    count: int = DEMO_EXPERIMENT_COUNT,
    seed: int = DEMO_SEED,
) -> list[DemoExperiment]:
    """Generate noisy, synthetic experiments with deterministic edge cases."""

    rng = random.Random(seed)
    start_date = date(2024, 1, 8)
    polyols = {
        "Polyester-2000": ("polyester_wpu", 0.7, 0.2),
        "Polyether-2000": ("polyether_wpu", -0.2, -0.6),
        "Polycarbonate-2000": ("polycarbonate_wpu", 0.4, 0.9),
    }
    diisocyanates = {"IPDI": (0.2, 0.1), "H12MDI": (0.5, 0.5)}
    substrates = [("PET", "Al"), ("PET", "PET"), ("PA", "PE"), ("PVC", "textile")]

    records: list[DemoExperiment] = []
    for index in range(count):
        polyol = rng.choice(list(polyols))
        family, polyol_dry_effect, polyol_wet_effect = polyols[polyol]
        diisocyanate = rng.choice(list(diisocyanates))
        diiso_dry_effect, diiso_wet_effect = diisocyanates[diisocyanate]
        substrate_a, substrate_b = rng.choice(substrates)

        solid_content = rng.uniform(35.0, 48.0)
        dmpa_fraction = rng.uniform(0.04, 0.08)
        polyol_fraction = rng.uniform(0.55, 0.61)
        diiso_fraction = rng.uniform(0.26, 0.31)
        chain_fraction = rng.uniform(0.035, 0.055)
        neutralizer_fraction = max(
            0.01,
            1 - polyol_fraction - diiso_fraction - dmpa_fraction - chain_fraction,
        )
        fraction_total = (
            polyol_fraction + diiso_fraction + dmpa_fraction + chain_fraction + neutralizer_fraction
        )
        scale = solid_content / fraction_total

        nco_oh_ratio = rng.uniform(1.15, 1.85)
        neutralization = rng.uniform(85.0, 105.0)
        drying_temperature = rng.uniform(55.0, 90.0)
        activation_temperature = rng.uniform(60.0, 105.0)
        bonding_pressure = rng.uniform(0.15, 0.55)
        optimum_nco_effect = -4.0 * (nco_oh_ratio - 1.5) ** 2
        dry_peel = (
            4.2
            + polyol_dry_effect
            + diiso_dry_effect
            + optimum_nco_effect
            + 0.018 * (activation_temperature - 80)
            + 0.7 * bonding_pressure
            + rng.gauss(0, 0.45)
        )
        wet_peel = (
            dry_peel * 0.55
            + polyol_wet_effect
            + diiso_wet_effect
            - 5.0 * max(dmpa_fraction - 0.055, 0)
            + rng.gauss(0, 0.35)
        )
        viscosity_mpas = (
            300 + 42 * (solid_content - 35) + 8200 * (dmpa_fraction - 0.04) + rng.gauss(0, 90)
        )

        failure_mode = "cohesive" if dry_peel >= 4.0 else "adhesive"
        quality_status = "valid"
        notes = "Synthetic demonstration record; not industrial formulation knowledge."
        if index % 37 == 0:
            dry_peel *= 0.45
            wet_peel *= 0.35
            failure_mode = "adhesive"
            notes += " Deliberate failed-experiment example."
        if index in {42, 113}:
            viscosity_mpas *= 8
            quality_status = "warning"
            notes += " Deliberate viscosity outlier."

        viscosity_value = max(viscosity_mpas, 1)
        viscosity_unit = "mPa·s"
        if index % 9 == 0:
            viscosity_value /= 1000
            viscosity_unit = "Pa·s"

        dry_peel_value = max(dry_peel, 0.1)
        wet_peel_value = max(wet_peel, 0.05)
        dry_peel_unit = wet_peel_unit = "N/15mm"
        if index % 11 == 0:
            dry_peel_value /= 1.5
            wet_peel_value /= 1.5
            dry_peel_unit = wet_peel_unit = "N/cm"
        normalized_wet_peel_value: float | None = round(wet_peel_value, 3)
        if index % 29 == 0:
            normalized_wet_peel_value = None
            quality_status = "warning"
            notes += " Deliberate missing wet-peel value."

        record = DemoExperiment(
            experiment_id=f"EXP-{index + 1:03d}",
            experiment_date=str(start_date + timedelta(days=index * 2)),
            formulation_family=family,
            substrate_a=substrate_a,
            substrate_b=substrate_b,
            operator=f"Demo Operator {(index % 4) + 1}",
            polyol_name=polyol,
            polyol_mass_g=round(polyol_fraction * scale, 4),
            diisocyanate_name=diisocyanate,
            diisocyanate_mass_g=round(diiso_fraction * scale, 4),
            dmpa_mass_g=round(dmpa_fraction * scale, 4),
            chain_extender_mass_g=round(chain_fraction * scale, 4),
            neutralizer_mass_g=round(neutralizer_fraction * scale, 4),
            water_mass_g=round(100 - solid_content, 4),
            nco_oh_ratio=round(nco_oh_ratio, 4),
            neutralization_degree_pct=round(neutralization, 2),
            prepolymer_temperature_c=round(rng.uniform(75, 90), 1),
            dispersion_speed_rpm=round(rng.uniform(1200, 2800), 0),
            drying_temperature_c=round(drying_temperature, 1),
            activation_temperature_c=round(activation_temperature, 1),
            bonding_pressure_mpa=round(bonding_pressure, 3),
            solid_content_pct=round(solid_content, 2),
            ph=round(rng.uniform(6.8, 8.6), 2),
            viscosity_value=round(viscosity_value, 3),
            viscosity_unit=viscosity_unit,
            dry_peel_value=round(dry_peel_value, 3),
            dry_peel_unit=dry_peel_unit,
            wet_peel_value=normalized_wet_peel_value,
            wet_peel_unit=wet_peel_unit,
            failure_mode=failure_mode,
            replicate_count=rng.choice([1, 2, 3]),
            standard_deviation=round(abs(rng.gauss(0.18, 0.07)), 3),
            data_quality_status=quality_status,
            notes=notes,
        )
        records.append(record)

    for duplicate_index in (59, 119, 179):
        if duplicate_index < len(records):
            source = records[duplicate_index - 1]
            current = records[duplicate_index]
            records[duplicate_index] = replace(
                source,
                experiment_id=current.experiment_id,
                experiment_date=current.experiment_date,
                operator=current.operator,
                data_quality_status="warning",
                notes=(
                    "Synthetic demonstration record; potential duplicate of "
                    f"{source.experiment_id}."
                ),
            )
    return records


def write_demo_csv(records: list[DemoExperiment], output_path: Path) -> None:
    """Write flat source records for ingestion and seeding demonstrations."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError("At least one demonstration record is required.")
    with output_path.open("w", encoding="utf-8", newline="") as file_handle:
        writer = csv.DictWriter(file_handle, fieldnames=list(asdict(records[0])))
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def normalize_demo_measurement(value: float | None, unit: str, target: str) -> float | None:
    """Normalize only the controlled units emitted by the demo generator."""

    if value is None:
        return None
    if target == "viscosity_mpas":
        if unit == "mPa·s":
            return value
        if unit == "Pa·s":
            return value * 1000
    if target in {"dry_peel_n_15mm", "wet_peel_n_15mm"}:
        if unit == "N/15mm":
            return value
        if unit == "N/cm":
            return value * 1.5
    raise ValueError(f"Unsupported demonstration unit '{unit}' for '{target}'.")
