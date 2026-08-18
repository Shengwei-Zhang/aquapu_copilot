"""Sample-level aggregation over immutable active literature releases."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from backend.domain.formal_literature import (
    FormalLiteratureEntity,
    FormalSampleDetail,
    FormalSampleListResponse,
    FormalSampleSummary,
)
from backend.domain.models import LiteratureEntityRecord, LiteratureRelease


class _ReleaseReader(Protocol):
    def list_releases(self) -> list[LiteratureRelease]: ...

    def entities_for_release(self, release_id: str) -> list[LiteratureEntityRecord]: ...


@dataclass
class _SampleAggregate:
    release: LiteratureRelease
    sample: FormalLiteratureEntity
    formulation_facts: list[FormalLiteratureEntity] = field(default_factory=list)
    procedure_steps: list[FormalLiteratureEntity] = field(default_factory=list)
    test_methods: list[FormalLiteratureEntity] = field(default_factory=list)
    measurements: list[FormalLiteratureEntity] = field(default_factory=list)
    experiment_series: list[FormalLiteratureEntity] = field(default_factory=list)
    unassigned_formulation_count: int = 0
    unassigned_procedure_count: int = 0
    unlinked_test_method_count: int = 0


class FormalLiteratureExplorerService:
    """Expose only formal entities from active releases, grouped by Sample."""

    def __init__(self, repository: _ReleaseReader) -> None:
        self._repository = repository

    def list_samples(
        self,
        *,
        offset: int,
        limit: int,
        document_id: str | None = None,
        query: str | None = None,
        availability: str | None = None,
        missing_status: str | None = None,
    ) -> FormalSampleListResponse:
        aggregates, releases = self._aggregates()
        summaries = [self._summary(item) for item in aggregates]
        if document_id:
            summaries = [item for item in summaries if item.document_id == document_id]
        if query:
            needle = query.casefold().strip()
            summaries = [
                item
                for item in summaries
                if needle
                in " ".join(
                    (
                        item.document_id,
                        item.sample_id,
                        item.sample_code,
                        item.display_name,
                        item.sample_role or "",
                    )
                ).casefold()
            ]
        if missing_status:
            summaries = [
                item for item in summaries if missing_status in item.missing_statuses
            ]
        if availability:
            summaries = self._filter_availability(summaries, availability)
        total = len(summaries)
        return FormalSampleListResponse(
            total=total,
            offset=offset,
            limit=limit,
            active_release_count=len(releases),
            active_document_count=len({item.document_id for item in releases}),
            items=summaries[offset : offset + limit],
        )

    @staticmethod
    def _filter_availability(
        summaries: list[FormalSampleSummary],
        availability: str,
    ) -> list[FormalSampleSummary]:
        if availability == "complete":
            return [item for item in summaries if item.all_entity_groups_present]
        if availability == "quantitative_ready":
            return [item for item in summaries if item.quantitative_ready]
        if availability == "has_measurement":
            return [item for item in summaries if item.measurement_count > 0]
        if availability == "has_formulation":
            return [item for item in summaries if item.formulation_fact_count > 0]
        if availability == "has_procedure":
            return [item for item in summaries if item.procedure_step_count > 0]
        if availability == "has_test_method":
            return [item for item in summaries if item.test_method_count > 0]
        if availability == "needs_attention":
            return [item for item in summaries if item.missing_statuses]
        return summaries

    def sample_detail(
        self,
        *,
        document_id: str,
        sample_id: str,
    ) -> FormalSampleDetail | None:
        aggregates, _ = self._aggregates()
        aggregate = next(
            (
                item
                for item in aggregates
                if item.release.document_id == document_id
                and item.sample.entity_id == sample_id
            ),
            None,
        )
        if aggregate is None:
            return None
        return FormalSampleDetail(
            summary=self._summary(aggregate),
            sample=aggregate.sample,
            formulation_facts=aggregate.formulation_facts,
            procedure_steps=aggregate.procedure_steps,
            test_methods=aggregate.test_methods,
            measurements=aggregate.measurements,
            experiment_series=aggregate.experiment_series,
        )

    def _aggregates(
        self,
    ) -> tuple[list[_SampleAggregate], list[LiteratureRelease]]:
        releases = sorted(
            (
                release
                for release in self._repository.list_releases()
                if release.status == "released"
            ),
            key=lambda item: (item.document_id, item.release_id),
        )
        aggregates: list[_SampleAggregate] = []
        for release in releases:
            aggregates.extend(self._release_aggregates(release))
        aggregates.sort(
            key=lambda item: (
                item.release.document_id,
                self._sample_code(item.sample).casefold(),
                item.sample.entity_id,
            )
        )
        return aggregates, releases

    def _release_aggregates(
        self,
        release: LiteratureRelease,
    ) -> list[_SampleAggregate]:
        entities = [self._entity(row) for row in self._repository.entities_for_release(
            release.release_id
        )]
        by_type: dict[str, list[FormalLiteratureEntity]] = {}
        for entity in entities:
            by_type.setdefault(entity.entity_type, []).append(entity)

        samples: dict[str, _SampleAggregate] = {
            entity.entity_id: _SampleAggregate(release=release, sample=entity)
            for entity in by_type.get("sample", [])
        }
        if not samples:
            return []

        formulation = by_type.get("formulation_fact", [])
        procedures = by_type.get("procedure_step", [])
        methods = by_type.get("test_method", [])
        measurements = by_type.get("measurement", [])
        series = by_type.get("experiment_series", [])

        for fact in formulation:
            linked_sample_id = self._linked_sample_id(fact)
            if linked_sample_id in samples:
                samples[linked_sample_id].formulation_facts.append(fact)

        for step in procedures:
            linked_ids = self._linked_procedure_sample_ids(step)
            for linked_id in linked_ids:
                if linked_id in samples:
                    samples[linked_id].procedure_steps.append(step)

        for measurement in measurements:
            linked_sample_id = self._linked_sample_id(measurement)
            if linked_sample_id in samples:
                samples[linked_sample_id].measurements.append(measurement)

        methods_by_id = {entity.entity_id: entity for entity in methods}
        methods_by_id.update(
            {
                entity.test_method_id: entity
                for entity in methods
                if entity.test_method_id is not None
            }
        )
        for sample_id, aggregate in samples.items():
            method_ids = {
                entity.test_method_id
                for entity in aggregate.measurements
                if entity.test_method_id
            }
            method_ids.update(
                entity.entity_id
                for entity in methods
                if self._linked_sample_id(entity) == sample_id
            )
            aggregate.test_methods = self._unique_entities(
                [methods_by_id[item] for item in sorted(method_ids) if item in methods_by_id]
            )

        for series_entity in series:
            member_ids = self._string_list(series_entity.payload.get("sample_ids"))
            for member_id in member_ids:
                if member_id in samples:
                    samples[member_id].experiment_series.append(series_entity)

        assigned_fact_ids = {
            entity.entity_id
            for aggregate in samples.values()
            for entity in aggregate.formulation_facts
        }
        assigned_step_ids = {
            entity.entity_id
            for aggregate in samples.values()
            for entity in aggregate.procedure_steps
        }
        referenced_method_ids = {
            entity.entity_id
            for aggregate in samples.values()
            for entity in aggregate.test_methods
        }
        for aggregate in samples.values():
            aggregate.unassigned_formulation_count = len(
                {item.entity_id for item in formulation} - assigned_fact_ids
            )
            aggregate.unassigned_procedure_count = len(
                {item.entity_id for item in procedures} - assigned_step_ids
            )
            aggregate.unlinked_test_method_count = len(
                {item.entity_id for item in methods} - referenced_method_ids
            )
            aggregate.formulation_facts = self._unique_entities(
                aggregate.formulation_facts
            )
            aggregate.procedure_steps = self._unique_entities(aggregate.procedure_steps)
            aggregate.measurements = self._unique_entities(aggregate.measurements)
            aggregate.experiment_series = self._unique_entities(
                aggregate.experiment_series
            )
        return list(samples.values())

    def _summary(self, aggregate: _SampleAggregate) -> FormalSampleSummary:
        formulation_count = len(aggregate.formulation_facts)
        procedure_count = len(aggregate.procedure_steps)
        method_count = len(aggregate.test_methods)
        measurement_count = len(aggregate.measurements)
        missing_statuses: list[str] = []

        if formulation_count:
            formulation_status = "linked"
        elif aggregate.unassigned_formulation_count:
            formulation_status = "document_context_only"
            missing_statuses.append("formulation_unassigned")
        else:
            formulation_status = "not_reported"
            missing_statuses.append("no_formulation_fact")

        if procedure_count:
            procedure_status = "linked"
        elif aggregate.unassigned_procedure_count:
            procedure_status = "document_context_only"
            missing_statuses.append("procedure_unassigned")
        else:
            procedure_status = "not_reported"
            missing_statuses.append("no_procedure_step")

        if method_count:
            method_status = "linked_via_measurement"
        elif aggregate.unlinked_test_method_count:
            method_status = "document_context_only"
            missing_statuses.append("test_method_unlinked")
        else:
            method_status = "not_reported"
            missing_statuses.append("no_test_method")

        if measurement_count:
            measurement_status = "available"
        else:
            measurement_status = "not_reported"
            missing_statuses.append("no_formal_measurement")

        payload = aggregate.sample.payload
        series_ids = sorted(
            {
                item.entity_id for item in aggregate.experiment_series
            }
            | ({str(payload["series_id"])} if payload.get("series_id") else set())
        )
        return FormalSampleSummary(
            release_id=aggregate.release.release_id,
            document_id=aggregate.release.document_id,
            sample_id=aggregate.sample.entity_id,
            sample_code=self._sample_code(aggregate.sample),
            display_name=str(
                payload.get("display_name")
                or payload.get("canonical_sample_name")
                or self._sample_code(aggregate.sample)
            ),
            sample_role=self._optional_string(payload.get("sample_role")),
            series_ids=series_ids,
            review_authority=self._review_authority(aggregate.release),
            formulation_fact_count=formulation_count,
            procedure_step_count=procedure_count,
            test_method_count=method_count,
            measurement_count=measurement_count,
            formulation_status=formulation_status,
            procedure_status=procedure_status,
            test_method_status=method_status,
            measurement_status=measurement_status,
            missing_statuses=missing_statuses,
            document_unassigned_formulation_count=(
                aggregate.unassigned_formulation_count
            ),
            document_unassigned_procedure_count=aggregate.unassigned_procedure_count,
            document_unlinked_test_method_count=aggregate.unlinked_test_method_count,
            quantitative_ready=measurement_count > 0 and method_count > 0,
            all_entity_groups_present=all(
                count > 0
                for count in (
                    formulation_count,
                    procedure_count,
                    method_count,
                    measurement_count,
                )
            ),
        )

    @staticmethod
    def _entity(row: LiteratureEntityRecord) -> FormalLiteratureEntity:
        return FormalLiteratureEntity(
            entity_id=row.entity_id,
            entity_type=row.entity_type,
            document_id=row.document_id,
            sample_id=row.sample_id,
            test_method_id=row.test_method_id,
            canonical_field_code=row.canonical_field_code,
            evidence_ids=FormalLiteratureExplorerService._string_list(
                FormalLiteratureExplorerService._json_value(row.evidence_ids_json, [])
            ),
            payload=FormalLiteratureExplorerService._dict_value(
                FormalLiteratureExplorerService._json_value(row.payload_json, {})
            ),
        )

    @staticmethod
    def _linked_sample_id(entity: FormalLiteratureEntity) -> str | None:
        value = entity.sample_id or entity.payload.get("sample_id")
        return str(value) if value else None

    @staticmethod
    def _linked_procedure_sample_ids(entity: FormalLiteratureEntity) -> list[str]:
        identifiers = FormalLiteratureExplorerService._string_list(
            entity.payload.get("applies_to_sample_ids")
        )
        linked_sample_id = FormalLiteratureExplorerService._linked_sample_id(entity)
        if linked_sample_id:
            identifiers.append(linked_sample_id)
        return sorted(set(identifiers))

    @staticmethod
    def _sample_code(sample: FormalLiteratureEntity) -> str:
        value = (
            sample.payload.get("sample_code")
            or sample.payload.get("normalized_sample_code")
            or sample.payload.get("source_sample_label")
            or sample.entity_id
        )
        return str(value)

    @staticmethod
    def _review_authority(release: LiteratureRelease) -> str | None:
        manifest = FormalLiteratureExplorerService._dict_value(
            FormalLiteratureExplorerService._json_value(release.manifest_json, {})
        )
        value = manifest.get("review_authority")
        return str(value) if value else None

    @staticmethod
    def _unique_entities(
        entities: list[FormalLiteratureEntity],
    ) -> list[FormalLiteratureEntity]:
        return [
            entity
            for _, entity in sorted(
                {entity.entity_id: entity for entity in entities}.items()
            )
        ]

    @staticmethod
    def _json_value(raw: str, fallback: Any) -> Any:
        try:
            return json.loads(raw)
        except (TypeError, json.JSONDecodeError):
            return fallback

    @staticmethod
    def _dict_value(value: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else {}

    @staticmethod
    def _string_list(value: Any) -> list[str]:
        if not isinstance(value, list):
            return []
        return [str(item) for item in value if isinstance(item, str) and item]

    @staticmethod
    def _optional_string(value: Any) -> str | None:
        return str(value) if value not in (None, "") else None
