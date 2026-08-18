"""Bounded next-experiment API integration test."""

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import get_session
from backend.domain.models import (
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureRelease,
)
from backend.main import create_app
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments


def test_recommendation_api_returns_three_bounded_candidates(
    db_session: Session,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=55))

    def override_session() -> Iterator[Session]:
        yield db_session

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'unused.db'}",
        model_artifact_dir=tmp_path / "models",
    )
    monkeypatch.setattr(
        "backend.api.routers.recommendations.get_settings",
        lambda: settings,
    )
    app = create_app()
    app.dependency_overrides[get_session] = override_session
    payload = {
        "substrate_a": "PVC",
        "substrate_b": "textile",
        "minimum_dry_peel_n_15mm": 4.0,
        "minimum_wet_peel_n_15mm": 2.0,
        "viscosity_min_mpas": 500,
        "viscosity_max_mpas": 5000,
        "minimum_solid_content_pct": 30,
        "approved_polyols": [
            "Polyester-2000",
            "Polyether-2000",
            "Polycarbonate-2000",
        ],
        "approved_diisocyanates": ["IPDI", "H12MDI"],
        "allow_crosslinker": False,
        "candidate_pool_size": 120,
        "variable_ranges": [{"feature": "nco_oh_ratio", "minimum": 1.2, "maximum": 1.7}],
    }

    with TestClient(app) as client:
        response = client.post(
            "/api/v1/recommendations/generate",
            json=payload,
        )

    assert response.status_code == 200
    result = response.json()
    assert result["training_data_source"] == "synthetic_demo"
    assert result["historical_experiment_count"] == 55
    assert len(result["selected_candidates"]) == 3
    assert set(result["model_ids"]) == {
        "dry_peel_n_15mm",
        "wet_peel_n_15mm",
        "viscosity_mpas",
    }
    for candidate in result["selected_candidates"]:
        formulation = candidate["formulation_variables"]
        assert formulation["polyol"] in payload["approved_polyols"]
        assert formulation["diisocyanate"] in payload["approved_diisocyanates"]
        assert formulation["crosslinker_wt_pct"] == 0
        assert 1.2 <= candidate["process_variables"]["nco_oh_ratio"] <= 1.7
        assert candidate["nearest_historical_experiments"]
        assert candidate["recommended_validation_tests"]
        assert 0 <= candidate["out_of_distribution_score"] <= 1


def test_literature_baseline_api_uses_formal_release_entities(
    db_session: Session,
) -> None:
    release = LiteratureRelease(
        release_id="LREL-DESIGN-1",
        document_id="LIT-DESIGN-1",
        source_sha256="a" * 64,
        package_sha256="b" * 64,
        review_revision_id="review-r1",
        review_artifact_path="review.json",
        reviewer="reviewer",
        status="released",
        entity_count=4,
        evidence_count=3,
        manifest_json='{"review_authority":"human_roundtrip"}',
        created_at=datetime.now(UTC),
    )
    common = {
        "release_id": release.release_id,
        "document_id": release.document_id,
        "sample_id": "SMP-DESIGN-1",
        "evidence_ids_json": json.dumps(
            ["EVD-DESIGN-1", "EVD-DESIGN-ALIAS", "EVD-DESIGN-OTHER"]
        ),
    }
    entities = [
        LiteratureEntityRecord(
            **common,
            entity_type="sample",
            entity_id="SMP-DESIGN-1",
            searchable_text="WPU-Design-1",
            payload_json=json.dumps({"sample_code": "WPU-Design-1"}),
        ),
        LiteratureEntityRecord(
            **common,
            entity_type="formulation_fact",
            entity_id="FACT-DESIGN-1",
            canonical_field_code="formulation.polyol",
            searchable_text="PTMG formulation polyol",
            payload_json=json.dumps(
                {
                    "sample_id": "SMP-DESIGN-1",
                    "material_name_raw": "PTMG",
                    "raw_value": 100,
                    "raw_unit": "g",
                }
            ),
        ),
        LiteratureEntityRecord(
            **common,
            entity_type="test_method",
            entity_id="TM-DESIGN-1",
            test_method_id="TM-DESIGN-1",
            searchable_text="peel strength method",
            payload_json=json.dumps(
                {
                    "sample_id": "SMP-DESIGN-1",
                    "substrate_pair": ["PVC", "textile"],
                }
            ),
        ),
        LiteratureEntityRecord(
            **common,
            entity_type="measurement",
            entity_id="MEAS-DESIGN-1",
            test_method_id="TM-DESIGN-1",
            canonical_field_code="adhesion.dry_peel",
            searchable_text="dry peel 5 N per 15 mm",
            payload_json=json.dumps(
                {
                    "sample_id": "SMP-DESIGN-1",
                    "raw_value": 5,
                    "raw_unit": "N/15 mm",
                }
            ),
        ),
    ]
    quote = "WPU-Design-1 used PTMG and had a dry peel value of 5 N/15 mm."
    evidence = [
        LiteratureEvidenceRecord(
            release_id=release.release_id,
            document_id=release.document_id,
            evidence_id="EVD-DESIGN-1",
            page_number=4,
            source_quote=quote,
            locator_json=json.dumps(
                {"locator_type": "page", "source_checksum": "c" * 64}
            ),
        ),
        LiteratureEvidenceRecord(
            release_id=release.release_id,
            document_id=release.document_id,
            evidence_id="EVD-DESIGN-ALIAS",
            page_number=4,
            source_quote=quote,
            locator_json=json.dumps(
                {"locator_type": "page", "source_checksum": "c" * 64}
            ),
        ),
        LiteratureEvidenceRecord(
            release_id=release.release_id,
            document_id=release.document_id,
            evidence_id="EVD-DESIGN-OTHER",
            page_number=5,
            source_quote=quote,
            locator_json=json.dumps(
                {"locator_type": "page", "source_checksum": "d" * 64}
            ),
        ),
    ]
    LiteratureReleaseRepository(db_session).replace_release(release, entities, evidence)

    def override_session() -> Iterator[Session]:
        yield db_session

    app = create_app()
    app.dependency_overrides[get_session] = override_session
    with TestClient(app) as client:
        options_response = client.get(
            "/api/v1/recommendations/literature-baselines/options"
        )
        response = client.post(
            "/api/v1/recommendations/literature-baselines",
            json={
                "substrate_a": "PVC",
                "substrate_b": "textile",
                "require_measurement": True,
            },
        )

    assert options_response.status_code == 200
    options = options_response.json()
    assert "PVC" in options["substrate_options"]
    assert "textile" in options["substrate_options"]
    assert any(
        item["kind"] == "sample"
        and item["query"] == "SMP-DESIGN-1"
        and item["document_id"] == "LIT-DESIGN-1"
        for item in options["search_suggestions"]
    )
    assert response.status_code == 200
    result = response.json()
    assert result["data_source"] == "formal_reviewed_literature"
    assert result["eligible_sample_count"] == 1
    assert result["candidates"][0]["sample_id"] == "SMP-DESIGN-1"
    assert result["candidates"][0]["measurements"][0]["entity_id"] == "MEAS-DESIGN-1"
    candidate = result["candidates"][0]
    assert len(candidate["evidence"]) == 2
    assert candidate["raw_evidence_anchor_count"] == 3
    assert candidate["evidence_aliases_folded"] == 1
    canonical = next(
        item for item in candidate["evidence"] if item["evidence_id"] == "EVD-DESIGN-1"
    )
    assert canonical["alias_evidence_ids"] == ["EVD-DESIGN-ALIAS"]
    assert canonical["raw_anchor_count"] == 2
    assert candidate["measurements"][0]["evidence_ids"] == [
        "EVD-DESIGN-1",
        "EVD-DESIGN-OTHER",
    ]
