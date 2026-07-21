"""Nearest-experiment retrieval tests."""

from sqlmodel import Session

from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.similarity_service import find_similar_experiments


def test_similarity_returns_ranked_non_self_neighbors(db_session: Session) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=15))
    result = find_similar_experiments(
        ExperimentRepository(db_session),
        "EXP-001",
        limit=4,
    )

    assert result is not None
    assert len(result.items) == 4
    assert all(item.experiment.experiment_id != "EXP-001" for item in result.items)
    assert [item.distance for item in result.items] == sorted(
        item.distance for item in result.items
    )
    assert all(item.shared_numeric_features > 0 for item in result.items)
    assert result.feature_basis


def test_similarity_returns_none_for_unknown_experiment(db_session: Session) -> None:
    result = find_similar_experiments(
        ExperimentRepository(db_session),
        "UNKNOWN",
    )

    assert result is None
