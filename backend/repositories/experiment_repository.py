"""Persistence operations for structured experiments."""

from collections.abc import Sequence
from dataclasses import dataclass

from sqlalchemy import exists, func, or_
from sqlalchemy.sql.elements import ColumnElement
from sqlmodel import Session, col, select

from backend.domain.models import (
    CharacterizationResult,
    Experiment,
    FormulationComponent,
    ImportedComponentAmount,
    ProcessConditions,
    ProvenanceRecord,
)
from backend.domain.schemas import (
    CharacterizationResultRead,
    ComponentRead,
    ExperimentDetail,
    ExperimentFilterOptions,
    ExperimentSummary,
    NumericRange,
    ProcessConditionsRead,
)
from backend.services.material_normalization import resolve_material_identity


@dataclass(frozen=True)
class ExperimentBundle:
    """All normalized records persisted for one experiment."""

    experiment: Experiment
    components: list[FormulationComponent]
    process_conditions: ProcessConditions
    characterization_results: CharacterizationResult
    provenance: ProvenanceRecord | list[ProvenanceRecord] | None = None
    reported_amounts: tuple[ImportedComponentAmount, ...] = ()


class ExperimentRepository:
    """Repository boundary for experiment persistence and read models."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def add(self, bundle: ExperimentBundle) -> None:
        """Persist a complete experiment atomically."""

        self._session.add(bundle.experiment)
        self._session.add_all(bundle.components)
        self._session.add_all(bundle.reported_amounts)
        self._session.add(bundle.process_conditions)
        self._session.add(bundle.characterization_results)
        if isinstance(bundle.provenance, list):
            self._session.add_all(bundle.provenance)
        elif bundle.provenance is not None:
            self._session.add(bundle.provenance)
        self._session.commit()

    def exists(self, experiment_id: str) -> bool:
        """Return whether an experiment identifier is already present."""

        return self._session.get(Experiment, experiment_id) is not None

    def search(
        self,
        *,
        offset: int,
        limit: int,
        formulation_family: str | None = None,
        substrate: str | None = None,
        source_type: str | None = None,
        data_quality_status: str | None = None,
        polyol: str | None = None,
        diisocyanate: str | None = None,
        nco_oh_min: float | None = None,
        nco_oh_max: float | None = None,
        solid_content_min: float | None = None,
        viscosity_max: float | None = None,
    ) -> tuple[int, list[ExperimentSummary]]:
        """Return filtered, paginated experiment summaries."""

        filters: list[ColumnElement[bool]] = []
        if formulation_family:
            filters.append(col(Experiment.formulation_family) == formulation_family)
        if substrate:
            filters.append(
                or_(
                    col(Experiment.substrate_a) == substrate,
                    col(Experiment.substrate_b) == substrate,
                )
            )
        if source_type:
            filters.append(col(Experiment.source_type) == source_type)
        if data_quality_status:
            filters.append(col(Experiment.data_quality_status) == data_quality_status)
        if polyol:
            filters.append(
                exists()
                .where(col(FormulationComponent.experiment_id) == col(Experiment.experiment_id))
                .where(col(FormulationComponent.component_role) == "polyol")
                .where(col(FormulationComponent.component_name) == polyol)
            )
        if diisocyanate:
            filters.append(
                exists()
                .where(col(FormulationComponent.experiment_id) == col(Experiment.experiment_id))
                .where(col(FormulationComponent.component_role) == "diisocyanate")
                .where(col(FormulationComponent.component_name) == diisocyanate)
            )
        if nco_oh_min is not None:
            filters.append(col(ProcessConditions.nco_oh_ratio) >= nco_oh_min)
        if nco_oh_max is not None:
            filters.append(col(ProcessConditions.nco_oh_ratio) <= nco_oh_max)
        if solid_content_min is not None:
            filters.append(col(CharacterizationResult.solid_content_pct) >= solid_content_min)
        if viscosity_max is not None:
            filters.append(col(CharacterizationResult.viscosity_mpas) <= viscosity_max)

        count_statement = (
            select(func.count())
            .select_from(Experiment)
            .join(ProcessConditions, isouter=True)
            .join(CharacterizationResult, isouter=True)
        )
        statement = (
            select(Experiment)
            .join(ProcessConditions, isouter=True)
            .join(CharacterizationResult, isouter=True)
            .order_by(col(Experiment.experiment_id))
        )
        for expression in filters:
            count_statement = count_statement.where(expression)
            statement = statement.where(expression)

        total = int(self._session.exec(count_statement).one())
        experiments = self._session.exec(statement.offset(offset).limit(limit)).all()
        return total, [self._to_summary(experiment) for experiment in experiments]

    def filter_options(self, *, source_type: str | None = None) -> ExperimentFilterOptions:
        """Return distinct categorical values and numeric dataset ranges."""

        experiment_source_filter = (
            col(Experiment.source_type) == source_type if source_type else None
        )
        formulation_statement = select(Experiment.formulation_family).distinct()
        substrate_a_statement = select(Experiment.substrate_a).distinct()
        substrate_b_statement = select(Experiment.substrate_b).distinct()
        status_statement = select(Experiment.data_quality_status).distinct()
        source_statement = select(Experiment.source_type).distinct()
        if experiment_source_filter is not None:
            formulation_statement = formulation_statement.where(experiment_source_filter)
            substrate_a_statement = substrate_a_statement.where(experiment_source_filter)
            substrate_b_statement = substrate_b_statement.where(experiment_source_filter)
            status_statement = status_statement.where(experiment_source_filter)
            source_statement = source_statement.where(experiment_source_filter)
        formulation_families = _sorted_strings(
            self._session.exec(formulation_statement).all()
        )
        substrates = _sorted_strings(
            [
                *self._session.exec(substrate_a_statement).all(),
                *self._session.exec(substrate_b_statement).all(),
            ]
        )
        polyol_statement = (
            select(FormulationComponent.component_name)
            .join(Experiment)
            .where(col(FormulationComponent.component_role) == "polyol")
            .distinct()
        )
        diisocyanate_statement = (
            select(FormulationComponent.component_name)
            .join(Experiment)
            .where(col(FormulationComponent.component_role) == "diisocyanate")
            .distinct()
        )
        if experiment_source_filter is not None:
            polyol_statement = polyol_statement.where(experiment_source_filter)
            diisocyanate_statement = diisocyanate_statement.where(
                experiment_source_filter
            )
        polyols = _sorted_strings(self._session.exec(polyol_statement).all())
        diisocyanates = _sorted_strings(
            self._session.exec(diisocyanate_statement).all()
        )
        statuses = _sorted_strings(self._session.exec(status_statement).all())
        source_types = _sorted_strings(self._session.exec(source_statement).all())
        nco_statement = select(
            func.min(ProcessConditions.nco_oh_ratio),
            func.max(ProcessConditions.nco_oh_ratio),
        ).join(Experiment)
        solid_statement = select(
            func.min(CharacterizationResult.solid_content_pct),
            func.max(CharacterizationResult.solid_content_pct),
        ).join(Experiment)
        viscosity_statement = select(
            func.min(CharacterizationResult.viscosity_mpas),
            func.max(CharacterizationResult.viscosity_mpas),
        ).join(Experiment)
        if experiment_source_filter is not None:
            nco_statement = nco_statement.where(experiment_source_filter)
            solid_statement = solid_statement.where(experiment_source_filter)
            viscosity_statement = viscosity_statement.where(experiment_source_filter)
        nco_range = self._session.exec(nco_statement).one()
        solid_range = self._session.exec(solid_statement).one()
        viscosity_range = self._session.exec(viscosity_statement).one()
        return ExperimentFilterOptions(
            formulation_families=formulation_families,
            substrates=substrates,
            polyols=polyols,
            diisocyanates=diisocyanates,
            source_types=source_types,
            data_quality_statuses=statuses,
            nco_oh_ratio=NumericRange(minimum=nco_range[0], maximum=nco_range[1]),
            solid_content_pct=NumericRange(
                minimum=solid_range[0],
                maximum=solid_range[1],
            ),
            viscosity_mpas=NumericRange(
                minimum=viscosity_range[0],
                maximum=viscosity_range[1],
            ),
        )

    def all_details(self, *, source_type: str | None = None) -> list[ExperimentDetail]:
        """Return all complete records for bounded in-memory analytics."""

        statement = select(Experiment.experiment_id).order_by(
            col(Experiment.experiment_id)
        )
        if source_type:
            statement = statement.where(col(Experiment.source_type) == source_type)
        experiment_ids = self._session.exec(statement).all()
        return [
            detail
            for experiment_id in experiment_ids
            if (detail := self.get(experiment_id)) is not None
        ]

    def summary(self, experiment_id: str) -> ExperimentSummary | None:
        """Return one compact experiment representation."""

        experiment = self._session.get(Experiment, experiment_id)
        return self._to_summary(experiment) if experiment else None

    def get(self, experiment_id: str) -> ExperimentDetail | None:
        """Return one complete experiment, or ``None`` when absent."""

        experiment = self._session.get(Experiment, experiment_id)
        if experiment is None:
            return None

        components = self._session.exec(
            select(FormulationComponent)
            .where(FormulationComponent.experiment_id == experiment_id)
            .order_by(col(FormulationComponent.id))
        ).all()
        process = self._session.get(ProcessConditions, experiment_id)
        results = self._session.get(CharacterizationResult, experiment_id)
        read_components = [ComponentRead.model_validate(item) for item in components]
        if experiment.source_type == "file_import" and read_components:
            amounts = self._session.exec(
                select(ImportedComponentAmount).where(
                    ImportedComponentAmount.experiment_id == experiment_id
                )
            ).all()
            amounts_by_key = {(row.component_name, row.component_role): row for row in amounts}
            for item in read_components:
                if extra := amounts_by_key.get((item.component_name, item.component_role)):
                    item.reported_amount = extra.reported_amount
                    item.reported_unit = extra.reported_unit
                    item.volume_ml = extra.volume_ml
                    item.expanded_name = extra.expanded_name
                    item.mn_g_mol = extra.mn_g_mol
                item.material_identity = resolve_material_identity(
                    item.component_name, expanded_name=item.expanded_name
                )
                item.smiles = item.material_identity.smiles
        return ExperimentDetail(
            experiment_id=experiment.experiment_id,
            experiment_date=experiment.experiment_date,
            formulation_family=experiment.formulation_family,
            substrate_a=experiment.substrate_a,
            substrate_b=experiment.substrate_b,
            operator=experiment.operator,
            source_type=experiment.source_type,
            source_id=experiment.source_id,
            notes=experiment.notes,
            data_quality_status=experiment.data_quality_status,
            components=read_components,
            process_conditions=(ProcessConditionsRead.model_validate(process) if process else None),
            characterization_results=(
                CharacterizationResultRead.model_validate(results) if results else None
            ),
        )

    def _to_summary(self, experiment: Experiment) -> ExperimentSummary:
        components = self._session.exec(
            select(FormulationComponent).where(
                FormulationComponent.experiment_id == experiment.experiment_id
            )
        ).all()
        process = self._session.get(ProcessConditions, experiment.experiment_id)
        results = self._session.get(CharacterizationResult, experiment.experiment_id)

        def names_for_role(role: str) -> str | None:
            names = {item.component_name for item in components if item.component_role == role}
            return " + ".join(sorted(names)) or None
        return ExperimentSummary(
            experiment_id=experiment.experiment_id,
            experiment_date=experiment.experiment_date,
            formulation_family=experiment.formulation_family,
            substrate_a=experiment.substrate_a,
            substrate_b=experiment.substrate_b,
            source_type=experiment.source_type,
            data_quality_status=experiment.data_quality_status,
            polyol=names_for_role("polyol"),
            diisocyanate=names_for_role("diisocyanate"),
            nco_oh_ratio=process.nco_oh_ratio if process else None,
            solid_content_pct=results.solid_content_pct if results else None,
            viscosity_mpas=results.viscosity_mpas if results else None,
            dry_peel_n_15mm=results.dry_peel_n_15mm if results else None,
            wet_peel_n_15mm=results.wet_peel_n_15mm if results else None,
        )


def _sorted_strings(values: Sequence[str | None]) -> list[str]:
    return sorted({value for value in values if value})
