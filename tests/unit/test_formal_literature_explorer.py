"""Tests for active-release Sample aggregation."""

from __future__ import annotations

import json
from datetime import UTC, datetime

from backend.domain.models import LiteratureEntityRecord, LiteratureRelease
from backend.services.formal_literature_explorer import FormalLiteratureExplorerService


class _Repository:
    def __init__(
        self,
        releases: list[LiteratureRelease],
        entities: dict[str, list[LiteratureEntityRecord]],
    ) -> None:
        self.releases = releases
        self.entities = entities

    def list_releases(self) -> list[LiteratureRelease]:
        return self.releases

    def entities_for_release(self, release_id: str) -> list[LiteratureEntityRecord]:
        return self.entities[release_id]


def _release(release_id: str, *, status: str = "released") -> LiteratureRelease:
    return LiteratureRelease(
        release_id=release_id,
        document_id="DOC-1",
        source_sha256="a" * 64,
        package_sha256="b" * 64,
        review_revision_id="review-r1",
        review_artifact_path="review.json",
        reviewer="reviewer",
        status=status,
        manifest_json=json.dumps({"review_authority": "human_roundtrip"}),
        created_at=datetime.now(UTC),
    )


def _entity(
    release_id: str,
    entity_type: str,
    entity_id: str,
    *,
    sample_id: str | None = None,
    test_method_id: str | None = None,
    payload: dict[str, object] | None = None,
) -> LiteratureEntityRecord:
    value = payload or {}
    return LiteratureEntityRecord(
        release_id=release_id,
        document_id="DOC-1",
        entity_type=entity_type,
        entity_id=entity_id,
        sample_id=sample_id,
        test_method_id=test_method_id,
        evidence_ids_json='["EVD-1"]',
        searchable_text=json.dumps(value),
        payload_json=json.dumps(value),
    )


def test_groups_only_explicit_sample_relations_from_active_release() -> None:
    active = _release("REL-A")
    stale = _release("REL-OLD", status="superseded")
    entities = [
        _entity(
            "REL-A",
            "sample",
            "SMP-1",
            sample_id="SMP-1",
            payload={"sample_code": "A-1", "sample_role": "example"},
        ),
        _entity(
            "REL-A",
            "sample",
            "SMP-2",
            sample_id="SMP-2",
            payload={"sample_code": "A-2"},
        ),
        _entity("REL-A", "formulation_fact", "FACT-1", sample_id="SMP-1"),
        _entity(
            "REL-A",
            "procedure_step",
            "STEP-1",
            payload={"applies_to_sample_ids": ["SMP-1"]},
        ),
        _entity("REL-A", "procedure_step", "STEP-CONTEXT"),
        _entity("REL-A", "test_method", "TM-1", test_method_id="TM-1"),
        _entity("REL-A", "test_method", "TM-CONTEXT", test_method_id="TM-CONTEXT"),
        _entity(
            "REL-A",
            "measurement",
            "MEAS-1",
            sample_id="SMP-1",
            test_method_id="TM-1",
        ),
        _entity(
            "REL-A",
            "experiment_series",
            "SER-1",
            payload={"sample_ids": ["SMP-1", "SMP-2"]},
        ),
    ]
    repository = _Repository(
        [active, stale],
        {"REL-A": entities, "REL-OLD": [_entity("REL-OLD", "sample", "STALE")]},
    )

    result = FormalLiteratureExplorerService(repository).list_samples(
        offset=0, limit=20
    )

    assert result.total == 2
    assert result.active_release_count == 1
    sample_one = next(item for item in result.items if item.sample_id == "SMP-1")
    assert sample_one.formulation_fact_count == 1
    assert sample_one.procedure_step_count == 1
    assert sample_one.test_method_count == 1
    assert sample_one.measurement_count == 1
    assert sample_one.quantitative_ready is True
    assert sample_one.document_unassigned_procedure_count == 1
    assert sample_one.document_unlinked_test_method_count == 1
    assert sample_one.series_ids == ["SER-1"]

    sample_two = next(item for item in result.items if item.sample_id == "SMP-2")
    assert sample_two.formulation_status == "not_reported"
    assert sample_two.procedure_status == "document_context_only"
    assert sample_two.test_method_status == "document_context_only"
    assert sample_two.measurement_status == "not_reported"
    assert "no_formal_measurement" in sample_two.missing_statuses


def test_detail_and_missing_filter_preserve_explicit_missing_state() -> None:
    release = _release("REL-A")
    repository = _Repository(
        [release],
        {
            "REL-A": [
                _entity(
                    "REL-A",
                    "sample",
                    "SMP-1",
                    sample_id="SMP-1",
                    payload={"sample_code": "A-1"},
                )
            ]
        },
    )
    service = FormalLiteratureExplorerService(repository)

    result = service.list_samples(
        offset=0,
        limit=20,
        missing_status="no_formal_measurement",
    )
    detail = service.sample_detail(document_id="DOC-1", sample_id="SMP-1")

    assert result.total == 1
    assert detail is not None
    assert detail.formulation_facts == []
    assert detail.procedure_steps == []
    assert detail.test_methods == []
    assert detail.measurements == []
    assert service.sample_detail(document_id="DOC-X", sample_id="SMP-1") is None


def test_positive_availability_filters_are_supported() -> None:
    release = _release("REL-A")
    repository = _Repository(
        [release],
        {
            "REL-A": [
                _entity(
                    "REL-A",
                    "sample",
                    "SMP-1",
                    sample_id="SMP-1",
                    payload={"sample_code": "A-1"},
                ),
                _entity("REL-A", "test_method", "TM-1", test_method_id="TM-1"),
                _entity(
                    "REL-A",
                    "measurement",
                    "MEAS-1",
                    sample_id="SMP-1",
                    test_method_id="TM-1",
                ),
            ]
        },
    )
    service = FormalLiteratureExplorerService(repository)

    ready = service.list_samples(
        offset=0, limit=20, availability="quantitative_ready"
    )
    complete = service.list_samples(offset=0, limit=20, availability="complete")

    assert ready.total == 1
    assert complete.total == 0
