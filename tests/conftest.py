"""Shared isolated database fixtures."""

import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlmodel import Session

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, init_db
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.llm.routing.models import RoutingPolicy
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.unified_finalization_v311 import (
    finalize_package_v311,
)
from backend.services.literature.unified_pipeline_v2 import (
    run_pilot_correction_v2,
)
from backend.services.literature.unified_pipeline_v3 import run_pilot_semantic_v3
from backend.services.literature.unified_pipeline_v31 import (
    run_pilot_hardening_v31,
)


@pytest.fixture(autouse=True)
def require_local_pilot_assets(
    request: pytest.FixtureRequest,
) -> None:
    """Skip local operational-pilot tests in the source-only release."""

    if request.node.get_closest_marker("pilot_assets") is None:
        return
    settings = get_settings()
    required = (
        settings.unified_interim_dir
        / settings.pilot_document_ids[0]
        / "final_package_v311.json",
        settings.unified_interim_dir
        / settings.pilot_document_ids[1]
        / "final_package_v311.json",
        settings.review_path(settings.pilot_extraction_workbook_name),
        settings.review_path(settings.pilot_review_template_name),
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        pytest.skip(
            "Local pilot artifacts are excluded from the source-only release."
        )


@pytest.fixture
def db_session(tmp_path: Path) -> Iterator[Session]:
    """Yield a session backed by a fresh temporary SQLite database."""

    database_path = tmp_path / "test.db"
    engine = create_db_engine(f"sqlite:///{database_path}")
    init_db(engine)
    with Session(engine) as session:
        yield session
    engine.dispose()


@pytest.fixture(scope="session")
def v2_packages(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[str, DocumentPackage]:
    """Build the two deterministic v2 pilots once without API calls."""

    literature_dir = Path("data/real_data/literature")
    if not literature_dir.exists():
        pytest.skip("Real pilot PDFs are not available in this environment.")
    interim = tmp_path_factory.mktemp("unified-v2")
    settings = get_settings().model_copy(update={"unified_interim_dir": interim})
    packages = run_pilot_correction_v2(
        literature_dir=literature_dir,
        settings=settings,
    )
    return {package.document.document_id: package for package in packages}


@pytest.fixture(scope="session")
def v3_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[
    dict[str, DocumentPackage],
    list[dict[str, object]],
    list[dict[str, object]],
]:
    """Build semantic v3 pilots once without API calls."""

    literature_dir = Path("data/real_data/literature")
    if not literature_dir.exists():
        pytest.skip("Real pilot PDFs are not available in this environment.")
    interim = tmp_path_factory.mktemp("unified-v3")
    settings = get_settings().model_copy(update={"unified_interim_dir": interim})
    packages, cells, completeness = run_pilot_semantic_v3(
        literature_dir=literature_dir,
        settings=settings,
    )
    return (
        {package.document.document_id: package for package in packages},
        cells,
        completeness,
    )


@pytest.fixture(scope="session")
def v3_packages(
    v3_result: tuple[
        dict[str, DocumentPackage],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> dict[str, DocumentPackage]:
    return v3_result[0]


@pytest.fixture(scope="session")
def v31_result(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[
    dict[str, DocumentPackage],
    dict[str, list[dict[str, object]]],
]:
    literature_dir = Path("data/real_data/literature")
    if not literature_dir.exists():
        pytest.skip("Real pilot PDFs are not available in this environment.")
    interim = tmp_path_factory.mktemp("unified-v31")
    settings = get_settings().model_copy(update={"unified_interim_dir": interim})
    run_pilot_semantic_v3(
        literature_dir=literature_dir,
        settings=settings,
    )
    packages, validations = run_pilot_hardening_v31(
        literature_dir=literature_dir,
        settings=settings,
    )
    return (
        {package.document.document_id: package for package in packages},
        validations,
    )


@pytest.fixture(scope="session")
def v31_packages(
    v31_result: tuple[
        dict[str, DocumentPackage],
        dict[str, list[dict[str, object]]],
    ],
) -> dict[str, DocumentPackage]:
    return v31_result[0]


@pytest.fixture(scope="session")
def v311_packages(
    v31_packages: dict[str, DocumentPackage],
) -> dict[str, DocumentPackage]:
    return {
        document_id: finalize_package_v311(package.model_copy(deep=True))
        for document_id, package in v31_packages.items()
    }


@pytest.fixture
def routing_settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="mock",
        deepseek_routing_config=Path("config/deepseek_routing.yaml"),
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "usage.csv",
        deepseek_routing_report_json_path=tmp_path / "report.json",
        deepseek_routing_report_markdown_path=tmp_path / "report.md",
    )


@pytest.fixture
def routing_policy(routing_settings: Settings) -> RoutingPolicy:
    return load_routing_policy(routing_settings)


@pytest.fixture
def ai_review_workspace(
    tmp_path: Path,
) -> tuple[Settings, Path, Path, Path]:
    """Copy private AI-review inputs into an isolated workspace."""

    source_review_dir = Path("data/review")
    review_dir = tmp_path / "review"
    ai_dir = review_dir / "ai_review"
    evaluation_dir = tmp_path / "evaluation"
    ai_dir.mkdir(parents=True)
    evaluation_dir.mkdir()
    source = review_dir / "unified_extraction_review_v3_1_1.xlsx"
    template = review_dir / "pilot_human_review_template.xlsx"
    ai_review = ai_dir / "pilot_human_review_gpt56_reviewed.xlsx"
    shutil.copy2(
        source_review_dir / source.name,
        source,
    )
    shutil.copy2(
        source_review_dir / template.name,
        template,
    )
    shutil.copy2(
        source_review_dir / "ai_review" / ai_review.name,
        ai_review,
    )
    settings = Settings(
        _env_file=None,
        review_output_dir=review_dir,
        evaluation_output_dir=evaluation_dir,
        gold_dir=Path("evaluation/gold"),
    )
    output = ai_dir / (
        "unified_extraction_review_v3_1_1_ai_reviewed.xlsx"
    )
    return settings, ai_review, source, output
