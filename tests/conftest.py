"""Shared isolated database fixtures."""

import csv
import shutil
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest
from sqlmodel import Session

from backend.core.config import Settings, get_settings
from backend.core.database import create_db_engine, init_db
from backend.domain.unified_extraction_schemas import DocumentPackage
from backend.llm.routing.models import RoutingPolicy
from backend.llm.routing.policies import load_routing_policy
from backend.services.literature.single_document_pipeline import (
    SingleDocumentPipelineService,
)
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


def pytest_collection_modifyitems(
    config: pytest.Config,
    items: list[pytest.Item],
) -> None:
    """Skip operational regression tests when their private artifacts are absent.

    The repository intentionally excludes source documents, provider captures, and
    generated stage artifacts. Tests carrying ``artifact_data`` still run in a full
    local workspace, while a source-only GitHub checkout reports an explicit skip
    instead of failing later with an unhelpful ``FileNotFoundError``.
    """

    root = Path(str(config.rootpath)).resolve()
    for item in items:
        marker = item.get_closest_marker("artifact_data")
        if marker is None:
            continue
        if not marker.args:
            raise pytest.UsageError(
                "artifact_data requires at least one relative path"
            )
        required = tuple(root / Path(str(value)) for value in marker.args)
        missing = [path for path in required if not path.exists()]
        if not missing:
            continue
        rendered = ", ".join(
            path.relative_to(root).as_posix() for path in missing
        )
        item.add_marker(
            pytest.mark.skip(
                reason=(
                    "Local runtime artifacts are excluded from the source-only "
                    f"release: {rendered}"
                )
            )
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
def single_document_workspace(
    tmp_path: Path,
) -> tuple[Settings, Path, str, SingleDocumentPipelineService]:
    """Build one isolated non-Pilot document and manifest."""

    document_id = "LIT-TEST-EN-001"
    literature_dir = tmp_path / "data/real_data/literature"
    registry_dir = tmp_path / "data/registry"
    evaluation_dir = tmp_path / "data/evaluation"
    literature_dir.mkdir(parents=True)
    registry_dir.mkdir(parents=True)
    evaluation_dir.mkdir(parents=True)
    pdf_path = literature_dir / "single-test.pdf"
    document = pymupdf.open()
    for text in (
        "Experimental materials and synthesis of waterborne polyurethane.",
        "Results and characterization methods.",
    ):
        page = document.new_page()
        page.insert_text((72, 72), text)
    document.save(pdf_path)
    document.close()
    material_source = Path("data/registry/material_dictionary.csv")
    shutil.copy2(
        material_source,
        registry_dir / material_source.name,
    )
    manifest = evaluation_dir / "heterogeneous_pilot_batch_1.csv"
    fields = (
        "document_id",
        "filename",
        "language",
        "document_type",
        "pdf_quality",
        "page_count",
        "has_tables",
        "has_cross_page_tables",
        "figure_dependency",
        "has_explicit_sample_ids",
        "has_supporting_information",
        "procedure_complexity",
        "unit_complexity",
        "expected_difficulty",
        "selection_reason",
        "processing_status",
        "machine_audit_status",
        "ai_review_status",
        "human_spot_check_status",
        "analysis_release_status",
    )
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerow(
            {
                "document_id": document_id,
                "filename": pdf_path.name,
                "language": "en",
                "document_type": "journal_article",
                "pdf_quality": "native_text",
                "page_count": 2,
                "has_tables": "false",
                "has_cross_page_tables": "false",
                "figure_dependency": "low",
                "has_explicit_sample_ids": "false",
                "has_supporting_information": "false",
                "procedure_complexity": "low",
                "unit_complexity": "low",
                "expected_difficulty": "medium",
                "selection_reason": "Test English journal.",
                "processing_status": "selected",
                "machine_audit_status": "not_started",
                "ai_review_status": "not_started",
                "human_spot_check_status": "not_performed",
                "analysis_release_status": "excluded",
            }
        )
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        deepseek_routing_config=Path(
            "config/deepseek_routing.yaml"
        ).resolve(),
        review_output_dir=Path("data/review"),
        evaluation_output_dir=Path("data/evaluation"),
        gold_dir=Path("evaluation/gold"),
        heterogeneous_batch_manifest=manifest,
        heterogeneous_interim_root=Path(
            "data/interim/heterogeneous_batch_1"
        ),
        heterogeneous_review_root=Path(
            "data/review/heterogeneous_batch_1"
        ),
        heterogeneous_evaluation_root=Path(
            "data/evaluation/heterogeneous_batch_1"
        ),
        llm_provider="mock",
    )
    service = SingleDocumentPipelineService(
        settings,
        manifest_path=manifest,
    )
    return settings, manifest, document_id, service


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
