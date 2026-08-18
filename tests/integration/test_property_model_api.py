"""Property analytics and model lifecycle API tests."""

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
