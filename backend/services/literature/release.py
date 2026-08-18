"""Explicit, idempotent release of reviewed Literature V2 packages."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from ast import literal_eval
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureHybridSearchResponse,
    LiteratureReleaseListResponse,
    LiteratureReleaseResponse,
)
from backend.domain.models import (
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureRelease,
)
from backend.domain.unified_extraction_schemas import document_package_from_canonical_payload
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.literature.stage4a_rows import procedure_steps
from backend.services.vector_store import ChromaVectorStore

ENTITY_COLLECTIONS = {
    "samples": "sample",
    "formulation_facts": "formulation_fact",
    "procedures": "procedure",
    "test_methods": "test_method",
    "measurements": "measurement",
    "derived_features": "derived_feature",
    "experiment_series": "experiment_series",
}


class LiteratureReleaseError(RuntimeError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _stable_id(prefix: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode()).hexdigest()[:20].upper()
    return f"{prefix}-{digest}"


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


ENTITY_ID_VERSION = "literature-release-entity-id-v2"
VECTOR_METADATA_VERSION = "literature-formal-vector-metadata-v3"


def _document_metadata_value(value: Any, default: str) -> str:
    """Recover a scalar from legacy Stage 2 field-resolution payloads."""

    resolved = value
    if isinstance(resolved, str) and resolved.lstrip().startswith("{"):
        with suppress(ValueError, SyntaxError):
            resolved = literal_eval(resolved)
    if isinstance(resolved, dict):
        resolved = resolved.get("value")
    if resolved is None or str(resolved).strip() == "":
        return default
    return str(resolved)


def _entity_id(entity: dict[str, Any], entity_type: str | None = None) -> str:
    """Return the entity's own identity, never one of its dependency IDs."""

    keys_by_type = {
        "sample": ("sample_id",),
        "formulation_fact": ("fact_id",),
        "procedure_step": ("step_id", "procedure_step_id", "procedure_id"),
        "test_method": ("test_method_id",),
        "measurement": ("measurement_id",),
        "derived_feature": ("feature_id", "derived_feature_id"),
        "experiment_series": ("series_id", "experiment_series_id"),
    }
    keys = keys_by_type.get(entity_type or "") or (
        "fact_id",
        "step_id",
        "procedure_step_id",
        "procedure_id",
        "measurement_id",
        "feature_id",
        "derived_feature_id",
        "sample_id",
        "test_method_id",
        "series_id",
        "experiment_series_id",
    )
    for key in keys:
        if entity.get(key):
            return str(entity[key])
    raise LiteratureReleaseError("Formal entity is missing its canonical ID")


def _evidence_ids(entity: dict[str, Any]) -> list[str]:
    values: set[str] = set()
    for key, value in entity.items():
        if key == "evidence_id" and value:
            values.add(str(value))
        elif key.endswith("evidence_ids") and isinstance(value, list):
            values.update(str(item) for item in value if item)
    return sorted(values)


def _entity_evidence_map(payload: dict[str, Any]) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for row in _flatten_entities(payload):
        entity = row["payload"]
        result[_entity_id(entity, row["entity_type"])] = set(_evidence_ids(entity))
    return result


def _resolved_evidence_ids(
    entity: dict[str, Any],
    evidence_by_entity: dict[str, set[str]],
) -> list[str]:
    values = set(_evidence_ids(entity))
    for dependency_key in (
        "input_fact_ids",
        "input_procedure_step_ids",
        "sample_ids",
    ):
        for dependency_id in entity.get(dependency_key) or []:
            values.update(evidence_by_entity.get(str(dependency_id), set()))
    return sorted(values)


def _searchable(entity_type: str, entity: dict[str, Any]) -> str:
    return f"{entity_type} " + json.dumps(entity, ensure_ascii=False, sort_keys=True)


def _flatten_entities(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for collection, entity_type in ENTITY_COLLECTIONS.items():
        values = payload.get(collection) or []
        if collection == "procedures":
            for procedure in values:
                for step in procedure.get("steps") or []:
                    rows.append({"entity_type": "procedure_step", "payload": step})
            continue
        for entity in values:
            rows.append({"entity_type": entity_type, "payload": entity})
    return rows


def validate_formal_package(payload: dict[str, Any]) -> dict[str, Any]:
    try:
        package = document_package_from_canonical_payload(payload)
    except (ValueError, TypeError) as exc:
        sample_ids = {
            str(item.get("sample_id"))
            for item in payload.get("samples") or []
            if item.get("sample_id")
        }
        method_ids = {
            str(item.get("test_method_id"))
            for item in payload.get("test_methods") or []
            if item.get("test_method_id")
        }
        orphan_ids = {
            str(item.get("measurement_id"))
            for item in payload.get("measurements") or []
            if item.get("sample_id") not in sample_ids
            or item.get("test_method_id") not in method_ids
        }
        return {
            "valid": False,
            "errors": [f"package_schema_invalid:{exc}"],
            "formal_measurement_orphan": len(orphan_ids),
        }
    sample_ids = {item.sample_id for item in package.samples}
    method_ids = {item.test_method_id for item in package.test_methods}
    evidence_ids = {item.evidence_id for item in package.evidence_anchors}
    fact_ids = {item.fact_id for item in package.formulation_facts}
    step_ids = {item.step_id for item in procedure_steps(package)}
    errors: list[str] = []
    for sample in package.samples:
        if not sample.identity_evidence_ids:
            errors.append(f"sample_evidence_missing:{sample.sample_id}")
        elif not set(sample.identity_evidence_ids).issubset(evidence_ids):
            errors.append(f"sample_evidence_outside_package:{sample.sample_id}")
        if sample.series_id and sample.series_id not in {
            item.series_id for item in package.experiment_series
        }:
            errors.append(f"sample_series_orphan:{sample.sample_id}")
    for fact in package.formulation_facts:
        if fact.sample_id not in sample_ids:
            errors.append(f"formulation_orphan:{fact.fact_id}")
        if not set(fact.evidence_ids).issubset(evidence_ids):
            errors.append(f"formulation_evidence_missing:{fact.fact_id}")
    for step in procedure_steps(package):
        for sample_id in step.applies_to_sample_ids:
            if sample_id not in sample_ids:
                errors.append(f"procedure_sample_orphan:{step.step_id}:{sample_id}")
        if not set(step.evidence_ids).issubset(evidence_ids):
            errors.append(f"procedure_evidence_missing:{step.step_id}")
    for procedure in package.procedures:
        inherited_sample_ids = set(procedure.sample_ids)
        if not inherited_sample_ids.issubset(sample_ids):
            errors.append(f"procedure_sample_orphan:{procedure.procedure_id}")
        for step in procedure.steps:
            if not step.applies_to_sample_ids and not inherited_sample_ids:
                errors.append(f"procedure_assignment_missing:{step.step_id}")
    for method in package.test_methods:
        if not set(method.evidence_ids).issubset(evidence_ids):
            errors.append(f"method_evidence_missing:{method.test_method_id}")
    for measurement in package.measurements:
        if measurement.sample_id not in sample_ids:
            errors.append(f"measurement_sample_orphan:{measurement.measurement_id}")
        if measurement.test_method_id not in method_ids:
            errors.append(f"measurement_method_orphan:{measurement.measurement_id}")
        if not measurement.evidence_ids or not set(measurement.evidence_ids).issubset(
            evidence_ids
        ):
            errors.append(f"measurement_evidence_missing:{measurement.measurement_id}")
    for feature in package.derived_features:
        if feature.sample_id not in sample_ids:
            errors.append(f"derived_sample_orphan:{feature.feature_id}")
        if not set(feature.input_fact_ids).issubset(fact_ids):
            errors.append(f"derived_fact_trace_missing:{feature.feature_id}")
        if not set(feature.input_procedure_step_ids).issubset(step_ids):
            errors.append(f"derived_step_trace_missing:{feature.feature_id}")
    for series in package.experiment_series:
        if not series.sample_ids:
            errors.append(f"series_assignment_missing:{series.series_id}")
        if not set(series.sample_ids).issubset(sample_ids):
            errors.append(f"series_sample_orphan:{series.series_id}")
    return {
        "valid": not errors,
        "errors": errors,
        "formal_measurement_orphan": len(
            {
                value.rsplit(":", 1)[-1]
                for value in errors
                if value.startswith("measurement_")
            }
        ),
    }


def validate_release_readiness(payload: dict[str, Any]) -> dict[str, Any]:
    """Apply deployment-level gates beyond the permissive Stage 3C schema.

    A Stage 3C package may legitimately contain ``not_computable`` assessment
    records and empty legacy evidence placeholders.  Neither belongs in the
    formal release plane.  Keeping this distinction here prevents a future
    publisher from reintroducing the issues fixed by the pre-release hardening
    revision.
    """

    validation = validate_formal_package(payload)
    errors = list(validation["errors"])
    evidence = {
        str(item.get("evidence_id")): item
        for item in payload.get("evidence_anchors") or []
        if item.get("evidence_id")
    }
    for row in _flatten_entities(payload):
        entity = row["payload"]
        entity_id = _entity_id(entity, row["entity_type"])
        if row["entity_type"] == "derived_feature" and (
            str(entity.get("calculation_status") or "") != "computed"
        ):
            errors.append(f"nonformal_derived_feature:{entity_id}")
        release_status = entity.get("data_release_status")
        if release_status in {"excluded", "excluded_pending_human_review"}:
            errors.append(f"excluded_entity_in_formal_release:{entity_id}")
        for evidence_id in _evidence_ids(entity):
            item = evidence.get(evidence_id)
            if item is not None and not str(item.get("source_quote") or "").strip():
                errors.append(f"empty_bound_evidence:{entity_id}:{evidence_id}")
    return {
        **validation,
        "valid": not errors,
        "errors": errors,
        "release_contract_version": "formal-release-readiness-v1",
    }


class LiteratureReleaseService:
    def __init__(
        self,
        settings: Settings,
        session: Session,
        vector_store: ChromaVectorStore,
    ) -> None:
        self.settings = settings
        self.repository = LiteratureReleaseRepository(session)
        self.vector_store = vector_store

    def publish(
        self,
        *,
        document_id: str,
        reviewed_package_path: Path,
        review_revision_id: str,
        reviewer: str,
        confirm_release: bool,
        review_authority: str = "human_roundtrip",
    ) -> LiteratureReleaseResponse:
        if not confirm_release:
            raise LiteratureReleaseError("Explicit confirm_release=true is required")
        if review_authority not in {"human_roundtrip", "ai_final_delegated"}:
            raise LiteratureReleaseError("Unknown review authority")
        payload = json.loads(reviewed_package_path.read_text(encoding="utf-8"))
        if str((payload.get("document") or {}).get("document_id")) != document_id:
            raise LiteratureReleaseError("Reviewed package document_id mismatch")
        validation = validate_release_readiness(payload)
        if not validation["valid"]:
            raise LiteratureReleaseError(f"Formal package invalid: {validation['errors'][:10]}")
        package_sha = _sha(reviewed_package_path)
        existing = self.repository.by_document_package(document_id, package_sha)
        existing_manifest: dict[str, Any] = {}
        if existing is not None:
            with suppress(ValueError, TypeError):
                existing_manifest = json.loads(existing.manifest_json)
        identity_current = (
            existing_manifest.get("entity_identity_version") == ENTITY_ID_VERSION
        )
        vector_metadata_current = (
            existing_manifest.get("vector_metadata_version")
            == VECTOR_METADATA_VERSION
        )
        authority_current = (
            existing_manifest.get("review_authority") == review_authority
        )
        if existing is not None and identity_current and not authority_current:
            raise LiteratureReleaseError(
                "Existing release review authority does not match the requested authority"
            )
        if (
            existing is not None
            and existing.status == "released"
            and identity_current
            and vector_metadata_current
        ):
            manifest_path = (
                self.settings.literature_release_root
                / document_id
                / existing.release_id
                / "release_manifest.json"
            )
            manifest_sha = (
                _sha(manifest_path)
                if manifest_path.is_file()
                else hashlib.sha256(_json_bytes(json.loads(existing.manifest_json))).hexdigest()
            )
            return LiteratureReleaseResponse(
                release_id=existing.release_id,
                document_id=document_id,
                status=existing.status,
                entity_count=existing.entity_count,
                evidence_count=existing.evidence_count,
                package_sha256=existing.package_sha256,
                manifest_sha256=manifest_sha,
                vector_indexed_count=existing.vector_indexed_count,
                database_writes=0,
                idempotent_reuse=True,
            )
        release_id = _stable_id("LREL", document_id, package_sha)
        flattened = _flatten_entities(payload)
        evidence = list(payload.get("evidence_anchors") or [])
        evidence_ids = {str(item.get("evidence_id")) for item in evidence}
        evidence_by_id = {
            str(item.get("evidence_id")): item
            for item in evidence
            if item.get("evidence_id")
        }
        evidence_by_entity = _entity_evidence_map(payload)
        document = payload.get("document") or {}
        source_filename = _document_metadata_value(document.get("filename"), "")
        document_title = _document_metadata_value(
            document.get("title"),
            source_filename or document_id,
        )
        document_type = _document_metadata_value(
            document.get("document_type"),
            "document",
        )
        vectors: list[dict[str, Any]] = []
        entity_records: list[LiteratureEntityRecord] = []
        for row in flattened:
            entity = row["payload"]
            entity_id = _entity_id(entity, row["entity_type"])
            bound = _resolved_evidence_ids(entity, evidence_by_entity)
            if not set(bound).issubset(evidence_ids):
                raise LiteratureReleaseError(f"Entity evidence outside package: {entity_id}")
            searchable = _searchable(row["entity_type"], entity)
            vector = {
                "entity_type": row["entity_type"],
                "entity_id": entity_id,
                "sample_id": entity.get("sample_id"),
                "test_method_id": entity.get("test_method_id"),
                "canonical_field_code": entity.get("canonical_field_code")
                or entity.get("canonical_property_code"),
                "evidence_ids": bound,
                "searchable_text": searchable,
                "title": document_title,
                "document_type": document_type,
                "filename": source_filename,
            }
            if bound:
                first_evidence = evidence_by_id.get(bound[0]) or {}
                locator = first_evidence.get("locator") or {}
                vector["source_quote"] = str(first_evidence.get("source_quote") or "")
                vector["page_number"] = locator.get("pdf_page_index") or locator.get(
                    "page_number"
                )
            vectors.append(vector)
            entity_records.append(
                LiteratureEntityRecord(
                    release_id=release_id,
                    document_id=document_id,
                    entity_type=row["entity_type"],
                    entity_id=entity_id,
                    sample_id=vector["sample_id"],
                    test_method_id=vector["test_method_id"],
                    canonical_field_code=vector["canonical_field_code"],
                    evidence_ids_json=json.dumps(bound, ensure_ascii=False),
                    searchable_text=searchable,
                    payload_json=json.dumps(entity, ensure_ascii=False, sort_keys=True),
                )
            )
        bound_evidence_ids = {
            evidence_id
            for vector in vectors
            for evidence_id in vector["evidence_ids"]
        }
        evidence_records: list[LiteratureEvidenceRecord] = []
        for item in evidence:
            if str(item.get("evidence_id")) not in bound_evidence_ids:
                continue
            locator = item.get("locator") or {}
            evidence_records.append(
                LiteratureEvidenceRecord(
                    release_id=release_id,
                    document_id=document_id,
                    evidence_id=str(item["evidence_id"]),
                    page_number=locator.get("pdf_page_index") or locator.get("page_number"),
                    table_id=locator.get("table_id"),
                    cell_ref=locator.get("cell_ref"),
                    source_quote=str(item.get("source_quote") or ""),
                    locator_json=json.dumps(locator, ensure_ascii=False, sort_keys=True),
                )
            )
        manifest = {
            "version": "literature-release-v1",
            "release_id": release_id,
            "document_id": document_id,
            "package_sha256": package_sha,
            "review_revision_id": review_revision_id,
            "reviewed_artifact_path": reviewed_package_path.as_posix(),
            "source_sha256": str((payload.get("document") or {}).get("sha256") or ""),
            "reviewer": reviewer,
            "review_authority": review_authority,
            "human_accepted": review_authority == "human_roundtrip",
            "entity_count": len(entity_records),
            "evidence_count": len(evidence_records),
            "formal_measurement_orphan": 0,
            "unresolved_promoted": 0,
            "quarantined_promoted": 0,
            "entity_identity_version": ENTITY_ID_VERSION,
            "vector_metadata_version": VECTOR_METADATA_VERSION,
        }
        if existing is None:
            release = LiteratureRelease(
                release_id=release_id,
                document_id=document_id,
                source_sha256=str((payload.get("document") or {}).get("sha256") or ""),
                package_sha256=package_sha,
                review_revision_id=review_revision_id,
                review_artifact_path=reviewed_package_path.as_posix(),
                reviewer=reviewer,
                status="indexing",
                entity_count=len(entity_records),
                evidence_count=len(evidence_records),
                manifest_json=json.dumps(manifest, ensure_ascii=False, sort_keys=True),
                created_at=datetime.now(UTC),
            )
            self.repository.replace_release(release, entity_records, evidence_records)
            database_writes = 1 + len(entity_records) + len(evidence_records)
        else:
            if existing.release_id != release_id:
                raise LiteratureReleaseError("Release identity collision")
            release = existing
            release.status = "indexing"
            release.reviewer = reviewer
            release.review_revision_id = review_revision_id
            release.review_artifact_path = reviewed_package_path.as_posix()
            release.entity_count = len(entity_records)
            release.evidence_count = len(evidence_records)
            release.manifest_json = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
            self.repository.replace_release_contents(release, entity_records, evidence_records)
            database_writes = 1 + len(entity_records) + len(evidence_records)
        replaced_release_ids = tuple(
            row.release_id
            for row in self.repository.releases_for_document(document_id)
            if row.release_id != release_id and row.status == "released"
        )
        try:
            vector_count = self.vector_store.upsert_formal_entities(
                document_id=document_id,
                release_id=release_id,
                entities=vectors,
                replaced_release_ids=replaced_release_ids,
                review_authority=review_authority,
            )
        except Exception as exc:
            with suppress(Exception):
                self.vector_store.delete_formal_release(release_id)
            release.status = "vector_index_failed"
            self.repository.update_release(release)
            raise LiteratureReleaseError(f"Vector index failed: {exc}") from exc
        release.vector_indexed_count = vector_count
        release.released_at = datetime.now(UTC)
        manifest["released_at"] = release.released_at.isoformat()
        manifest["vector_indexed_count"] = vector_count
        release.manifest_json = json.dumps(manifest, ensure_ascii=False, sort_keys=True)
        self.repository.activate_release(release)
        release_dir = self.settings.literature_release_root / document_id / release_id
        _atomic_json(release_dir / "release_manifest.json", manifest)
        manifest_sha = _sha(release_dir / "release_manifest.json")
        return LiteratureReleaseResponse(
            release_id=release_id,
            document_id=document_id,
            status="released",
            entity_count=len(entity_records),
            evidence_count=len(evidence_records),
            package_sha256=package_sha,
            manifest_sha256=manifest_sha,
            vector_indexed_count=vector_count,
            database_writes=database_writes + 1,
        )

    def list_releases(self) -> LiteratureReleaseListResponse:
        # The product endpoint exposes the active formal data plane. Superseded
        # releases remain queryable in SQLite and on disk for lineage, but must
        # not be mistaken for additional released documents by the UI.
        rows = [
            row for row in self.repository.list_releases() if row.status == "released"
        ]
        return LiteratureReleaseListResponse(
            total=len(rows),
            items=[
                {
                    "release_id": row.release_id,
                    "document_id": row.document_id,
                    "status": row.status,
                    "entity_count": row.entity_count,
                    "evidence_count": row.evidence_count,
                    "vector_indexed_count": row.vector_indexed_count,
                    "released_at": row.released_at,
                    "package_sha256": row.package_sha256,
                    "review_authority": (
                        json.loads(row.manifest_json).get("review_authority")
                    ),
                }
                for row in rows
            ],
        )

    def analytics(self) -> dict[str, Any]:
        """Aggregate only active, reviewed releases used by SQL/Chroma search."""

        releases = [row for row in self.repository.list_releases() if row.status == "released"]
        entity_totals: dict[str, int] = {}
        authority_totals: dict[str, int] = {}
        measurement_fields: dict[str, int] = {}
        for release in releases:
            manifest = json.loads(release.manifest_json)
            authority = str(manifest.get("review_authority") or "unknown")
            authority_totals[authority] = authority_totals.get(authority, 0) + 1
            for entity in self.repository.entities_for_release(release.release_id):
                entity_totals[entity.entity_type] = entity_totals.get(entity.entity_type, 0) + 1
                if entity.entity_type == "measurement":
                    code = entity.canonical_field_code or "unmapped"
                    measurement_fields[code] = measurement_fields.get(code, 0) + 1
        return {
            "document_count": len(releases),
            "documents_with_formal_entities": sum(
                1 for row in releases if row.entity_count > 0
            ),
            "empty_formal_releases": sum(1 for row in releases if row.entity_count == 0),
            "entity_totals": dict(sorted(entity_totals.items())),
            "review_authorities": dict(sorted(authority_totals.items())),
            "measurement_fields": dict(
                sorted(measurement_fields.items(), key=lambda item: (-item[1], item[0]))
            ),
            "vector_indexed_count": sum(row.vector_indexed_count for row in releases),
            "release_status": "reviewed_formal_only",
        }

    def hybrid_search(
        self,
        *,
        query: str,
        document_id: str | None,
        entity_type: str | None,
        limit: int,
    ) -> LiteratureHybridSearchResponse:
        structured = self.repository.search_entities(
            query=query or None,
            document_id=document_id,
            entity_type=entity_type,
            limit=limit,
        )
        results: dict[tuple[str, str], dict[str, Any]] = {}
        evidence_cache: dict[str, dict[str, dict[str, Any]]] = {}
        authority_cache: dict[str, str] = {}

        def review_authority(release_id: str) -> str:
            if release_id not in authority_cache:
                release = self.repository.get(release_id)
                manifest = json.loads(release.manifest_json) if release is not None else {}
                authority_cache[release_id] = str(
                    manifest.get("review_authority") or "unknown"
                )
            return authority_cache[release_id]

        def evidence_payloads(
            release_id: str,
            evidence_ids: list[str],
        ) -> list[dict[str, Any]]:
            if release_id not in evidence_cache:
                evidence_cache[release_id] = {
                    item.evidence_id: {
                        "evidence_id": item.evidence_id,
                        "page_number": item.page_number,
                        "table_id": item.table_id,
                        "cell_ref": item.cell_ref,
                        "source_quote": item.source_quote,
                        "locator": json.loads(item.locator_json),
                    }
                    for item in self.repository.evidence_for_release(release_id)
                }
            return [
                evidence_cache[release_id][evidence_id]
                for evidence_id in evidence_ids
                if evidence_id in evidence_cache[release_id]
            ]

        for row in structured:
            bound_evidence = json.loads(row.evidence_ids_json)
            results[(row.document_id, row.entity_id)] = {
                "release_id": row.release_id,
                "review_authority": review_authority(row.release_id),
                "document_id": row.document_id,
                "entity_type": row.entity_type,
                "entity_id": row.entity_id,
                "payload": json.loads(row.payload_json),
                "evidence_ids": bound_evidence,
                "evidence": evidence_payloads(row.release_id, bound_evidence),
                "structured_match": True,
                "vector_score": None,
            }
        vector_status = "not_requested"
        if query.strip():
            vector_status = "available"
            try:
                vector_rows = self.vector_store.query(
                    query,
                    top_k=limit,
                    collections=("literature_formal_entities",),
                    metadata_filter={
                        key: value
                        for key, value in {
                            "document_id": document_id,
                            "entity_type": entity_type,
                        }.items()
                        if value
                    }
                    or None,
                )
            except Exception:
                vector_rows = []
                vector_status = "unavailable"
            for item in vector_rows:
                doc = str(item.metadata.get("document_id") or "")
                kind = str(item.metadata.get("entity_type") or "")
                entity_id_value = str(item.metadata.get("entity_id") or "")
                if document_id and doc != document_id:
                    continue
                if entity_type and kind != entity_type:
                    continue
                key = (doc, entity_id_value)
                existing = results.get(key)
                if existing is None:
                    database_row = self.repository.search_entities(
                        query=None,
                        document_id=doc,
                        entity_type=kind,
                        limit=10_000,
                    )
                    match = next(
                        (row for row in database_row if row.entity_id == entity_id_value),
                        None,
                    )
                    if match is None:
                        continue
                    existing = {
                        "release_id": match.release_id,
                        "review_authority": review_authority(match.release_id),
                        "document_id": doc,
                        "entity_type": kind,
                        "entity_id": entity_id_value,
                        "payload": json.loads(match.payload_json),
                        "evidence_ids": json.loads(match.evidence_ids_json),
                        "evidence": evidence_payloads(
                            match.release_id,
                            json.loads(match.evidence_ids_json),
                        ),
                        "structured_match": False,
                    }
                    results[key] = existing
                existing["vector_score"] = round(item.relevance_score, 6)
        items = sorted(
            results.values(),
            key=lambda item: (
                -(item.get("vector_score") or 0.0),
                not item.get("structured_match", False),
                item["document_id"],
                item["entity_type"],
                item["entity_id"],
            ),
        )[:limit]
        return LiteratureHybridSearchResponse(
            total=len(items),
            query=query,
            vector_status=vector_status,
            items=items,
        )
