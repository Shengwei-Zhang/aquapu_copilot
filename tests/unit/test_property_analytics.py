"""Property analysis and leakage-aware feature tests."""

from sqlmodel import Session

from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.property_analytics import analyze_property
from backend.services.property_features import extract_model_records


def test_property_analysis_reports_coverage_groups_and_correlations(
    db_session: Session,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=40))
    details = ExperimentRepository(db_session).all_details()

    result = analyze_property(details, "dry_peel_n_15mm", "polyol")

    assert result.total_experiments == 40
    assert result.available_count > 0
    assert result.statistics.mean is not None
    assert result.grouped_comparisons
    assert result.correlations
    assert [abs(item.coefficient) for item in result.correlations] == sorted(
        (abs(item.coefficient) for item in result.correlations),
        reverse=True,
    )


def test_target_is_excluded_from_post_characterization_features(
    db_session: Session,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=25))
    details = ExperimentRepository(db_session).all_details()

    records, categorical, numeric = extract_model_records(
        details,
        "viscosity_mpas",
        "post_characterization",
    )

    assert records
    assert categorical
    assert "viscosity_mpas" not in numeric
    assert "solid_content_pct" in numeric
