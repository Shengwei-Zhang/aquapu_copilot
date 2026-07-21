"""Deterministic business-rule validation for imported experiments."""

from typing import Any, Literal

from backend.domain.ingestion import ImportIssue

COMPONENT_MASS_FIELDS = (
    "polyol_mass_g",
    "diisocyanate_mass_g",
    "dmpa_mass_g",
    "chain_extender_mass_g",
    "neutralizer_mass_g",
    "water_mass_g",
)


def validate_import_row(
    data: dict[str, Any],
    *,
    row_number: int,
    mass_balance_min: float,
    mass_balance_max: float,
) -> list[ImportIssue]:
    """Apply transparent chemistry-adjacent data quality checks."""

    experiment_id = _optional_text(data.get("experiment_id"))
    issues: list[ImportIssue] = []

    def issue(
        severity: Literal["warning", "error"],
        code: str,
        message: str,
        field: str | None = None,
        source_value: str | float | int | None = None,
    ) -> None:
        issues.append(
            ImportIssue(
                row_number=row_number,
                experiment_id=experiment_id,
                field=field,
                severity=severity,
                code=code,
                message=message,
                source_value=source_value,
            )
        )

    if not experiment_id:
        issue("error", "missing_experiment_id", "Experiment ID is required.", "experiment_id")

    nco_oh_ratio = _optional_float(data.get("nco_oh_ratio"))
    if nco_oh_ratio is not None and nco_oh_ratio <= 0:
        issue(
            "error",
            "invalid_nco_oh_ratio",
            "NCO/OH ratio must be greater than zero.",
            "nco_oh_ratio",
            nco_oh_ratio,
        )

    viscosity = _optional_float(data.get("viscosity_mpas"))
    if viscosity is not None and viscosity < 0:
        issue(
            "error",
            "negative_viscosity",
            "Viscosity cannot be negative.",
            "viscosity_mpas",
            viscosity,
        )

    solid_content = _optional_float(data.get("solid_content_pct"))
    if solid_content is not None and not 0 <= solid_content <= 100:
        issue(
            "error",
            "invalid_solid_content",
            "Solid content must be between 0 and 100%.",
            "solid_content_pct",
            solid_content,
        )

    masses = [
        mass
        for field in COMPONENT_MASS_FIELDS
        if (mass := _optional_float(data.get(field))) is not None
    ]
    if masses:
        total_mass = sum(masses)
        if not mass_balance_min <= total_mass <= mass_balance_max:
            issue(
                "warning",
                "mass_balance_outside_tolerance",
                (
                    f"Total listed component mass is {total_mass:.3f}; expected "
                    f"{mass_balance_min:.1f}–{mass_balance_max:.1f} for the 100-part schema."
                ),
                "component_masses",
                round(total_mass, 6),
            )

    if not _optional_text(data.get("substrate_a")) or not _optional_text(data.get("substrate_b")):
        issue(
            "warning",
            "missing_substrate",
            "Both substrates are recommended for adhesive testing.",
            "substrate_a/substrate_b",
        )

    if _optional_float(data.get("polyol_mass_g")) is not None and not _optional_text(
        data.get("polyol_name")
    ):
        issue(
            "warning",
            "missing_component_name",
            "Polyol mass is present but the polyol name is missing.",
            "polyol_name",
        )
    if _optional_float(data.get("diisocyanate_mass_g")) is not None and not _optional_text(
        data.get("diisocyanate_name")
    ):
        issue(
            "warning",
            "missing_component_name",
            "Diisocyanate mass is present but its name is missing.",
            "diisocyanate_name",
        )
    return issues


def _optional_float(value: object) -> float | None:
    return float(value) if isinstance(value, int | float) else None


def _optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value.strip() else None
