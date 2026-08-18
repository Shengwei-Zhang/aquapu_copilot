"""Reviewed Literature V2 SQL/Chroma release contract tests."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import create_db_engine, init_db
from backend.domain.unified_extraction_schemas import canonical_document_package_payload
from backend.services.literature.pre_release_hardening import harden_formal_payload
from backend.services.literature.release import (
    LiteratureReleaseError,
    LiteratureReleaseService,
    _document_metadata_value,
    _entity_id,
    validate_formal_package,
    validate_release_readiness,
)
from tests.unit.test_literature_v2_stage4a import _synthetic_package


class _FakeVectorStore:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self.calls = 0
        self.review_authority: str | None = None
        self.last_metadata_filter: dict[str, str] | None = None

    def upsert_formal_entities(
        self,
        *,
        document_id: str,
        release_id: str,
        entities: list[dict[str, Any]],
        replaced_release_ids: tuple[str, ...] = (),
        review_authority: str = "human_roundtrip",
    ) -> int:
        del document_id, release_id, replaced_release_ids
        self.calls += 1
        self.review_authority = review_authority
        self.rows = list(entities)
        return len(entities)

    def query(
        self,
        question: str,
        *,
        top_k: int,
        collections: tuple[str, ...],
        metadata_filter: dict[str, str] | None = None,
    ) -> list[Any]:
        del question, top_k, collections
        self.last_metadata_filter = metadata_filter
        return []

    def delete_formal_release(self, release_id: str) -> None:
        del release_id


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_release_root=tmp_path / "releases",
    )


def test_release_requires_confirmation_and_is_idempotent(tmp_path: Path) -> None:
    package = _synthetic_package()
    payload, _ = harden_formal_payload(
        canonical_document_package_payload(package),
        review_authority="ai_final_delegated",
    )
    path = tmp_path / "reviewed_document_package.json"
    path.write_text(
        json.dumps(payload, ensure_ascii=False),
        encoding="utf-8",
    )
    engine = create_db_engine(f"sqlite:///{tmp_path / 'release.db'}")
    init_db(engine)
    vector_store = _FakeVectorStore()
    with Session(engine) as session:
        service = LiteratureReleaseService(
            _settings(tmp_path),
            session,
            vector_store,  # type: ignore[arg-type]
        )
        with pytest.raises(LiteratureReleaseError, match="confirm_release"):
            service.publish(
                document_id="DOC-1",
                reviewed_package_path=path,
                review_revision_id="human-r1",
                reviewer="reviewer",
                confirm_release=False,
            )
        first = service.publish(
            document_id="DOC-1",
            reviewed_package_path=path,
            review_revision_id="human-r1",
            reviewer="reviewer",
            confirm_release=True,
            review_authority="ai_final_delegated",
        )
        second = service.publish(
            document_id="DOC-1",
            reviewed_package_path=path,
            review_revision_id="human-r1",
            reviewer="reviewer",
            confirm_release=True,
            review_authority="ai_final_delegated",
        )
        search = service.hybrid_search(
            query="tensile",
            document_id="DOC-1",
            entity_type="measurement",
            limit=10,
        )
        analytics = service.analytics()

    assert first.status == "released"
    assert first.entity_count == 6
    assert first.evidence_count == 1
    assert first.vector_indexed_count == 6
    assert second.idempotent_reuse is True
    assert second.database_writes == 0
    assert vector_store.calls == 1
    assert vector_store.review_authority == "ai_final_delegated"
    assert vector_store.last_metadata_filter == {
        "document_id": "DOC-1",
        "entity_type": "measurement",
    }
    assert {row["title"] for row in vector_store.rows} == {package.document.title}
    assert {row["document_type"] for row in vector_store.rows} == {
        package.document.document_type
    }
    assert {row["filename"] for row in vector_store.rows} == {
        package.document.filename
    }
    assert search.total == 1
    assert search.items[0]["evidence"][0]["source_quote"] == "quoted evidence"
    manifest = json.loads(
        (
            tmp_path
            / "releases"
            / "DOC-1"
            / first.release_id
            / "release_manifest.json"
        ).read_text()
    )
    assert manifest["review_authority"] == "ai_final_delegated"
    assert manifest["human_accepted"] is False
    assert manifest["vector_metadata_version"] == "literature-formal-vector-metadata-v3"
    assert analytics["document_count"] == 1
    assert analytics["entity_totals"]["measurement"] == 1
    assert analytics["review_authorities"] == {"ai_final_delegated": 1}


def test_formal_package_validation_rejects_measurement_orphan() -> None:
    payload = canonical_document_package_payload(_synthetic_package())
    payload["test_methods"] = []

    validation = validate_formal_package(payload)

    assert validation["valid"] is False
    assert validation["formal_measurement_orphan"] == 1
    assert validation["errors"][0].startswith("package_schema_invalid:")


def test_release_uses_sample_id_before_series_membership_id() -> None:
    assert _entity_id(
        {"sample_id": "SMP-1", "series_id": "SERIES-1"}
    ) == "SMP-1"


def test_release_uses_measurement_identity_not_method_dependency() -> None:
    assert _entity_id(
        {"measurement_id": "MEAS-1", "test_method_id": "TM-1"},
        "measurement",
    ) == "MEAS-1"


def test_release_recovers_legacy_resolved_document_type() -> None:
    assert _document_metadata_value(
        "{'value': 'master_thesis', 'unresolved': False, 'evidence_ids': []}",
        "document",
    ) == "master_thesis"


def test_release_readiness_rejects_nonformal_derived_feature() -> None:
    payload = canonical_document_package_payload(_synthetic_package())
    payload["derived_features"][0]["calculation_status"] = "not_computable"
    payload["derived_features"][0]["value"] = None
    payload["derived_features"][0]["unit"] = None
    payload["derived_features"][0]["missing_reason"] = "not_reported"

    validation = validate_release_readiness(payload)

    assert validation["valid"] is False
    assert any(
        item.startswith("nonformal_derived_feature:") for item in validation["errors"]
    )
