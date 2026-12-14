"""Property analytics and model lifecycle API tests."""

import csv
import io
import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import get_session
from backend.domain.models import LiteratureEntityRecord, LiteratureRelease
from backend.main import create_app
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments


def test_property_analytics_and_model_lifecycle(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=45))

    def override_session() -> Iterator[Session]:
        yield db_session

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        model_artifact_dir=tmp_path / "models",
    )
    monkeypatch.setattr(
        "backend.api.routers.property_models.get_settings",
        lambda: settings,
    )
    app = create_app()
    app.dependency_overrides[get_session] = override_session

    with TestClient(app) as client:
        analytics_response = client.get(
            "/api/v1/analytics/properties/dry_peel_n_15mm",
            params={"group_by": "formulation_family"},
        )
        train_response = client.post(
            "/api/v1/models/train",
            json={
                "target": "dry_peel_n_15mm",
                "model_scope": "pre_experiment",
            },
        )
        model_id = train_response.json()["model_id"]
        list_response = client.get("/api/v1/models")
        card_response = client.get(f"/api/v1/models/{model_id}/metrics")
        missing_response = client.get("/api/v1/models/UNKNOWN")

    assert analytics_response.status_code == 200
    assert analytics_response.json()["total_experiments"] == 45
    assert analytics_response.json()["available_count"] > 0
    assert train_response.status_code == 200
    card = train_response.json()
    assert {item["algorithm"] for item in card["metrics"]} == {
        "median_baseline",
        "elastic_net",
        "random_forest",
        "extra_trees",
    }
    assert card["predictions"]
    assert card["feature_importance"]
    assert Path(card["artifact_path"]).exists()
    assert list_response.json()["total"] == 1
    assert card_response.status_code == 200
    assert missing_response.status_code == 404


def test_imported_training_uses_selected_batches_and_reports_holdout(
    db_session: Session, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(
        _env_file=None, upload_dir=tmp_path / "uploads", model_artifact_dir=tmp_path / "models"
    )
    monkeypatch.setattr("backend.api.routers.experiments.get_settings", lambda: settings)
    monkeypatch.setattr("backend.api.routers.property_models.get_settings", lambda: settings)

    def override_session() -> Iterator[Session]:
        yield db_session

    # Test fixtures with repeated formulations and a separate, incompatible protocol.
    seed_demo_experiments(db_session, generate_demo_experiments(count=5))
    ids = [f"FIXTURE-{i}" for i in range(24)]
    content_buffer = io.StringIO()
    writer = csv.writer(content_buffer)
    writer.writerow(
        [
            "experiment_id",
            "formulation_family",
            "substrate_a",
            "substrate_b",
            "test_standard",
            "nco_oh_ratio",
            "dry_peel_n_15mm",
            "components_json",
        ]
    )
    for i, batch in enumerate(ids):
        ingredients = [
            {"name": "IPDI", "role": "diisocyanate", "amount": 20 - i / 2, "unit": "g"},
            {"name": "DDI", "role": "diisocyanate", "amount": i / 2, "unit": "g"},
            {
                "name": "TEA",
                "expanded_name": "Triethylamine",
                "role": "neutralizer",
                "amount": 2,
                "unit": "mL",
            },
        ]
        writer.writerow(
            [
                batch,
                f"group-{i // 4}",
                "PET",
                "Al",
                "method-A",
                1.5,
                3 + i / 10,
                json.dumps(ingredients),
            ]
        )
    writer.writerow(["OTHER", "group-0", "PET", "Al", "method-B", 1.2, 3.1, ""])
    content = content_buffer.getvalue().encode()
    app = create_app()
    app.dependency_overrides[get_session] = override_session
    request = {
        "target": "dry_peel_n_15mm",
        "data_source": "file_import",
        "experiment_ids": ids,
        "max_holdout_mae": 0.5,
    }
    with TestClient(app) as client:
        upload = {"file": ("fixture.csv", content, "text/csv")}
        preview = client.post("/api/v1/experiments/import/preview", files=upload)
        assert preview.json()["ready_to_import"]
        assert client.post("/api/v1/experiments/import", files=upload).json()["inserted"] == 25
        detail = client.get(f"/api/v1/experiments/{ids[0]}").json()
        by_name = {item["component_name"]: item for item in detail["components"]}
        assert by_name["DDI"]["mass_g"] == 0
        assert by_name["IPDI"]["material_identity"]["pubchem_cid"] == 169132
        assert by_name["TEA"]["volume_ml"] == 2 and by_name["TEA"]["mass_g"] is None
        endpoint = "/api/v1/analytics/properties/dry_peel_n_15mm"
        assert client.get(endpoint).json()["total_experiments"] == 5
        assert (
            client.get(endpoint, params={"data_source": "file_import"}).json()["total_experiments"]
            == 25
        )
        train_path = "/api/v1/models/train"
        mixed = client.post(train_path, json={**request, "experiment_ids": [*ids, "OTHER"]})
        assert mixed.status_code == 422 and "test_standard" in mixed.json()["detail"]
        response = client.post(train_path, json=request)
        assert response.status_code == 200, response.text
        card = response.json()
        assert client.get(f"/api/v1/models/{card['model_id']}/metrics").json() == card
        assert client.get("/api/v1/models").json()["items"][0]["data_source"] == "file_import"

    assert card["sample_count"] == len(ids)
    columns = card["numeric_features"]
    assert (
        sum(
            col.startswith('ingredient["diisocyanate",') and col.endswith(".mass_g")
            for col in columns
        )
        == 2
    )
    assert sum(col.endswith(".volume_ml") for col in columns) == 1
    assert card["split_strategy"] == "grouped_formulation"
    assert card["test_standard"] == "method-A"
    assert set(card["training_groups"]).isdisjoint(card["holdout_groups"])
    assert set(card["training_experiment_ids"] + card["holdout_experiment_ids"]) == set(ids)
    assert {p["experiment_id"] for p in card["predictions"]} == set(card["holdout_experiment_ids"])
    errors = {item["algorithm"]: item["mae"] for item in card["metrics"]}
    selected = errors[card["selected_algorithm"]]
    assert card["meets_mae_threshold"] == (selected <= 0.5)
    assert card["holdout_baseline_outperformed"] == (selected < errors["median_baseline"])
    assert Path(card["artifact_path"]).is_file()
    assert ModelRepository(db_session).latest_for_target("dry_peel_n_15mm") is None


def test_formal_property_analytics_uses_active_release_measurements(
    db_session: Session,
) -> None:
    release = LiteratureRelease(
        release_id="LREL-ANALYTICS-1",
        document_id="LIT-ANALYTICS-1",
        source_sha256="a" * 64,
        package_sha256="b" * 64,
        review_revision_id="review-r1",
        review_artifact_path="review.json",
        reviewer="reviewer",
        status="released",
        entity_count=8,
        evidence_count=5,
        created_at=datetime.now(UTC),
    )
    entities: list[LiteratureEntityRecord] = []
    for index, sample_code in enumerate(("A-1", "A-2", "A-3"), start=1):
        sample_id = f"SMP-ANALYTICS-{index}"
        entities.append(
            LiteratureEntityRecord(
                release_id=release.release_id,
                document_id=release.document_id,
                entity_type="sample",
                entity_id=sample_id,
                sample_id=sample_id,
                evidence_ids_json=json.dumps([f"EVD-SAMPLE-{index}"]),
                searchable_text=sample_code,
                payload_json=json.dumps({"sample_code": sample_code}),
            )
        )
        raw_value: int | str = 8 + 2 * index
        if index == 2:
            raw_value = "12 ± 0.5"
        entities.append(
            LiteratureEntityRecord(
                release_id=release.release_id,
                document_id=release.document_id,
                entity_type="measurement",
                entity_id=f"MEAS-ANALYTICS-{index}",
                sample_id=sample_id,
                test_method_id="TM-ANALYTICS-1",
                canonical_field_code="water.absorption",
                evidence_ids_json=json.dumps([f"EVD-MEAS-{index}"]),
                searchable_text=f"water absorption {raw_value}%",
                payload_json=json.dumps(
                    {
                        "property_name": "Water absorption",
                        "raw_value": raw_value,
                        "raw_unit": "%",
                        "evidence_ids": [f"EVD-MEAS-{index}"],
                    }
                ),
            )
        )
    entities.extend(
        [
            LiteratureEntityRecord(
                release_id=release.release_id,
                document_id=release.document_id,
                entity_type="measurement",
                entity_id="MEAS-ANALYTICS-NONNUMERIC",
                sample_id="SMP-ANALYTICS-1",
                test_method_id="TM-ANALYTICS-1",
                canonical_field_code="water.absorption",
                evidence_ids_json='["EVD-NONNUMERIC"]',
                searchable_text="water absorption unresolved",
                payload_json=json.dumps(
                    {
                        "property_name": "Water absorption",
                        "raw_value": "unresolved",
                        "raw_unit": "%",
                    }
                ),
            ),
            LiteratureEntityRecord(
                release_id=release.release_id,
                document_id=release.document_id,
                entity_type="measurement",
                entity_id="MEAS-ANALYTICS-OTHER-UNIT",
                sample_id="SMP-ANALYTICS-1",
                test_method_id="TM-ANALYTICS-1",
                canonical_field_code="water.absorption",
                evidence_ids_json='["EVD-OTHER-UNIT"]',
                searchable_text="water absorption fraction 0.12",
                payload_json=json.dumps(
                    {
                        "property_name": "Water absorption",
                        "raw_value": 0.12,
                        "raw_unit": "fraction",
                    }
                ),
            ),
        ]
    )
    LiteratureReleaseRepository(db_session).replace_release(release, entities, [])

    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session

    with TestClient(app) as client:
        options_response = client.get("/api/v1/analytics/formal-properties")
        analytics_response = client.get(
            "/api/v1/analytics/formal-properties/water.absorption",
            params={"unit": "%", "group_by": "document_id"},
        )

    assert options_response.status_code == 200
    option = next(
        item
        for item in options_response.json()["properties"]
        if item["field_code"] == "water.absorption"
    )
    assert option["total_measurement_count"] == 5
    assert option["numeric_measurement_count"] == 4
    assert option["units"] == ["%", "fraction"]

    assert analytics_response.status_code == 200
    analytics = analytics_response.json()
    assert analytics["data_source"] == "formal_reviewed_literature"
    assert analytics["available_count"] == 3
    assert analytics["non_numeric_count"] == 1
    assert analytics["other_unit_count"] == 1
    assert analytics["statistics"]["mean"] == pytest.approx(12)
    assert {row["measurement_id"] for row in analytics["measurements"]} == {
        "MEAS-ANALYTICS-1",
        "MEAS-ANALYTICS-2",
        "MEAS-ANALYTICS-3",
    }
    assert all(row["evidence_ids"] for row in analytics["measurements"])
