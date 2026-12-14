"""Review-first experiment import service tests."""

import json
from io import BytesIO
from pathlib import Path

import pytest
from openpyxl import Workbook
from sqlmodel import Session

from backend.core.config import Settings
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.experiment_import import (
    commit_experiment_import,
    parse_tabular_file,
    preview_experiment_import,
)
from backend.services.property_features import experiment_to_flat_record


def _csv(experiment_id: str, viscosity: str = "1.2") -> bytes:
    return (
        "experiment_id,substrate_a,substrate_b,polyol_name,polyol_mass_g,"
        "diisocyanate_name,diisocyanate_mass_g,dmpa_mass_g,"
        "chain_extender_mass_g,neutralizer_mass_g,water_mass_g,"
        "nco_oh_ratio,solid_content_pct,viscosity_value,viscosity_unit,测试标准\n"
        f"{experiment_id},PET,Al,Polyester-2000,25,IPDI,12,2,1,1,59,"
        f"1.5,41,{viscosity},Pa·s,LAB-SOP-01\n"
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
    assert preview.detected_mapping["测试标准"] == "test_standard"
    assert repository.get("IMPORT-001") is None

    result = commit_experiment_import(
        content=content,
        filename="experiments.csv",
        custom_mapping=preview.detected_mapping,
        repository=repository,
        settings=settings,
    )

    assert result.inserted == 1
    detail = repository.get("IMPORT-001")
    assert detail is not None and detail.characterization_results is not None
    assert detail.characterization_results.test_standard == "LAB-SOP-01"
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


@pytest.mark.parametrize(
    ("ingredients", "legacy"),
    [
        ('[{"name":"A","role":"polyol","amount":-1,"unit":"g"}]', None),
        ('[{"name":"A","role":"polyol","amount":2,"unit":"drops"}]', None),
        ('[{"name":"A","role":"polyol","amount":2,"unit":"g"}]', 2),
        ("[]", None),
    ],
)
def test_ambiguous_or_invalid_component_quantities_are_not_persisted(
    db_session: Session, tmp_path: Path, ingredients: str, legacy: int | None
) -> None:
    workbook = Workbook()
    assert workbook.active is not None
    workbook.active.append(["experiment_id", "components_json", "polyol_mass_g"])
    workbook.active.append(["MIX-1", ingredients, legacy])
    buffer = BytesIO()
    workbook.save(buffer)
    repository = ExperimentRepository(db_session)
    result = commit_experiment_import(
        content=buffer.getvalue(),
        filename="invalid.xlsx",
        custom_mapping={},
        repository=repository,
        settings=Settings(_env_file=None, upload_dir=tmp_path / "uploads"),
    )
    assert result.inserted == 0
    assert any(issue.code == "invalid_components" for issue in result.issues)
    assert repository.get("MIX-1") is None


def test_xlsx_mixture_keeps_independent_quantities_and_polymer_grade(
    db_session: Session, tmp_path: Path
) -> None:
    workbook = Workbook()
    assert workbook.active is not None
    workbook.active.append(["experiment_id", "components_json"])
    workbook.active.append(
        [
            "MIX-2",
            json.dumps(
                [
                    {"name": "DDI", "role": "diisocyanate", "amount": 23430, "unit": "mg"},
                    {"name": "IPDI", "role": "diisocyanate", "amount": 7.81, "unit": "g"},
                    {
                        "name": "PTMEG",
                        "role": "polyol",
                        "amount": 30,
                        "unit": "g",
                        "mn_g_mol": 2000,
                        "supplier_grade": "industrial",
                    },
                    {"name": "TEA", "role": "neutralizer", "amount": 0.00241, "unit": "L"},
                ]
            ),
        ]
    )
    buffer = BytesIO()
    workbook.save(buffer)
    repository = ExperimentRepository(db_session)
    result = commit_experiment_import(
        content=buffer.getvalue(),
        filename="reviewed.xlsx",
        custom_mapping={},
        repository=repository,
        settings=Settings(_env_file=None, upload_dir=tmp_path / "uploads"),
    )
    assert result.inserted == 1
    detail = repository.get("MIX-2")
    assert detail is not None
    by_name = {item.component_name: item for item in detail.components}
    assert by_name["TEA"].smiles is None and by_name["TEA"].mass_g is None
    assert by_name["DDI"].reported_amount == 23430 and by_name["DDI"].reported_unit == "mg"
    assert by_name["PTMEG"].mn_g_mol == 2000 and by_name["PTMEG"].supplier_grade == "industrial"
    row = experiment_to_flat_record(detail)
    mass = sorted(
        v
        for k, v in row.items()
        if k.startswith('ingredient["diisocyanate",') and k.endswith(".mass_g")
    )
    shares = sorted(
        v
        for k, v in row.items()
        if k.startswith('ingredient["diisocyanate",') and k.endswith(".role_mass_pct")
    )
    assert mass == pytest.approx([7.81, 23.43]) and shares == pytest.approx([25, 75])
    assert [v for k, v in row.items() if k.endswith(".volume_ml")] == pytest.approx([2.41])
