"""Experiment repository tests."""

from dataclasses import replace

from sqlmodel import Session

from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import build_demo_bundle, seed_demo_experiments


def test_repository_lists_filters_and_reads_details(db_session: Session) -> None:
    records = generate_demo_experiments(count=8)
    inserted, skipped = seed_demo_experiments(db_session, records)
    repository = ExperimentRepository(db_session)

    total, items = repository.search(offset=0, limit=5)
    detail = repository.get("EXP-001")
    filtered_total, _ = repository.search(
        offset=0,
        limit=20,
        formulation_family=records[0].formulation_family,
    )
    component_total, _ = repository.search(
        offset=0,
        limit=20,
        polyol=records[0].polyol_name,
        nco_oh_min=1.0,
        nco_oh_max=2.0,
    )
    options = repository.filter_options()

    assert (inserted, skipped) == (8, 0)
    assert total == 8
    assert len(items) == 5
    assert detail is not None
    assert len(detail.components) == 6
    assert detail.characterization_results is not None
    assert filtered_total >= 1
    assert component_total >= 1
    assert records[0].polyol_name in options.polyols
    assert options.nco_oh_ratio.minimum is not None


def test_seed_is_idempotent(db_session: Session) -> None:
    records = generate_demo_experiments(count=3)

    assert seed_demo_experiments(db_session, records) == (3, 0)
    assert seed_demo_experiments(db_session, records) == (0, 3)


def test_options_and_details_can_exclude_legacy_projection(db_session: Session) -> None:
    records = generate_demo_experiments(count=3)
    seed_demo_experiments(db_session, records)
    legacy = replace(
        records[0],
        experiment_id="LEGACY-001",
        polyol_name="poly(tetrahydrofuran) ether",
        diisocyanate_name="isophorone diisocyanate",
    )
    legacy_bundle = build_demo_bundle(legacy)
    legacy_bundle.experiment.source_type = "gpt56_reviewed_literature"
    repository = ExperimentRepository(db_session)
    repository.add(legacy_bundle)

    synthetic_options = repository.filter_options(source_type="synthetic")

    assert "poly(tetrahydrofuran) ether" not in synthetic_options.polyols
    assert "isophorone diisocyanate" not in synthetic_options.diisocyanates
    assert synthetic_options.source_types == ["synthetic"]
    assert len(repository.all_details(source_type="synthetic")) == 3
