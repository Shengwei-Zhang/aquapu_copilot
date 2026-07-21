"""Review-first experiment import service tests."""

from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
from sqlmodel import Session

from backend.core.config import Settings
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.experiment_import import (
    commit_experiment_import,
    parse_tabular_file,
    preview_experiment_import,
)


def _csv(experiment_id: str, viscosity: str = "1.2") -> bytes:
    return (
        "experiment_id,substrate_a,substrate_b,polyol_name,polyol_mass_g,"
        "diisocyanate_name,diisocyanate_mass_g,dmpa_mass_g,"
        "chain_extender_mass_g,neutralizer_mass_g,water_mass_g,"
        "nco_oh_ratio,solid_content_pct,viscosity_value,viscosity_unit\n"
        f"{experiment_id},PET,Al,Polyester-2000,25,IPDI,12,2,1,1,59,"
        f"1.5,41,{viscosity},Pa·s\n"
    ).encode()


def test_preview_normalizes_then_commit_requires_explicit_call(
    db_session: Session,
    tmp_path: Path,
) -> None:
    repository = ExperimentRepository(db_session)
    settings = Settings(_env_file=None, upload_dir=tmp_path / "uploads")
    content = _csv("IMPORT-001")

    preview = preview_experiment_import(
        content=content,
        filename="experiments.csv",
        custom_mapping={},
        repository=repository,
        settings=settings,
    )

    assert preview.ready_to_import is True
    assert preview.rows[0].normalized_data["viscosity_mpas"] == 1200
    assert repository.get("IMPORT-001") is None

    result = commit_experiment_import(
        content=content,
        filename="experiments.csv",
        custom_mapping=preview.detected_mapping,
        repository=repository,
        settings=settings,
    )

    assert result.inserted == 1
    assert repository.get("IMPORT-001") is not None
    assert len(list((tmp_path / "uploads").iterdir())) == 1


def test_validation_error_blocks_entire_import(
    db_session: Session,
    tmp_path: Path,
) -> None:
    repository = ExperimentRepository(db_session)
    settings = Settings(_env_file=None, upload_dir=tmp_path / "uploads")

    preview = preview_experiment_import(
        content=_csv("IMPORT-ERROR", viscosity="-1"),
        filename="invalid.csv",
        custom_mapping={},
        repository=repository,
        settings=settings,
    )
    result = commit_experiment_import(
        content=_csv("IMPORT-ERROR", viscosity="-1"),
        filename="invalid.csv",
        custom_mapping=preview.detected_mapping,
        repository=repository,
        settings=settings,
    )

    assert preview.error_count == 1
    assert preview.ready_to_import is False
    assert result.inserted == 0
    assert repository.get("IMPORT-ERROR") is None


def test_xlsx_source_is_parsed() -> None:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["experiment_id", "solid_content_pct"])
    worksheet.append(["XLSX-001", 42.0])
    content = BytesIO()
    workbook.save(content)

    parsed = parse_tabular_file(content.getvalue(), "experiments.xlsx")

    assert parsed.columns == ["experiment_id", "solid_content_pct"]
    assert parsed.rows == [{"experiment_id": "XLSX-001", "solid_content_pct": 42.0}]
