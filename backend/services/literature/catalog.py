"""Read-only catalog over authoritative Stage 3C literature packages."""

from __future__ import annotations

import hashlib
import json
from ast import literal_eval
from collections import Counter
from pathlib import Path
from typing import Any

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureCatalogDocument,
    LiteratureCatalogResponse,
    LiteratureFactSearchResponse,
)
from backend.services.literature.stage3c_pipeline import validate_stage3c_artifact_set

ENTITY_COLLECTIONS = (
    "samples",
    "formulation_facts",
    "procedures",
    "test_methods",
    "measurements",
    "derived_features",
    "experiment_series",
)


class LiteratureCatalogService:
    """Discover active packages without reading stale revisions as final data."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()

    def list_documents(self) -> LiteratureCatalogResponse:
        items: list[LiteratureCatalogDocument] = []
        totals: Counter[str] = Counter()
        for document_id, artifact_dir, package in self._packages():
            document = package.get("document") or {}
            counts = {
                collection: len(package.get(collection) or [])
                for collection in ENTITY_COLLECTIONS
            }
            totals.update(counts)
            items.append(
                LiteratureCatalogDocument(
                    document_id=document_id,
                    title=_text(document.get("title")),
                    document_type=_enum_text(document.get("document_type"), "unknown"),
                    language=_enum_text(
                        document.get("primary_language") or document.get("language"),
                        "unknown",
                    ),
                    source_sha256=str(document.get("sha256") or ""),
                    artifact_dir=artifact_dir.as_posix(),
                    counts=counts,
                )
            )
        items.sort(key=lambda item: item.document_id)
        return LiteratureCatalogResponse(
            total=len(items),
            totals=dict(sorted(totals.items())),
            items=items,
        )

    def get_document(self, document_id: str) -> dict[str, Any]:
        for current_id, artifact_dir, package in self._packages():
            if current_id == document_id:
                return {
                    "document_id": current_id,
                    "artifact_dir": artifact_dir.as_posix(),
                    "document": package.get("document") or {},
                    **{
                        collection: package.get(collection) or []
                        for collection in ENTITY_COLLECTIONS
                    },
                    "evidence_anchors": package.get("evidence_anchors") or [],
                    "validation_issues": package.get("validation_issues") or [],
                }
        raise KeyError(document_id)

    def search_facts(
        self,
        *,
        entity_type: str | None,
        document_id: str | None,
        query: str | None,
        offset: int,
        limit: int,
    ) -> LiteratureFactSearchResponse:
        collections = (
            (entity_type,)
            if entity_type is not None
            else ENTITY_COLLECTIONS
        )
        unknown = set(collections) - set(ENTITY_COLLECTIONS)
        if unknown:
            raise ValueError(f"Unsupported entity type: {', '.join(sorted(unknown))}")
        needle = (query or "").strip().casefold()
        rows: list[dict[str, Any]] = []
        for current_id, _artifact_dir, package in self._packages():
            if document_id and current_id != document_id:
                continue
            for collection in collections:
                for entity in package.get(collection) or []:
                    if not isinstance(entity, dict):
                        continue
                    if needle and needle not in json.dumps(
                        entity,
                        ensure_ascii=False,
                        sort_keys=True,
                    ).casefold():
                        continue
                    rows.append(
                        {
                            "document_id": current_id,
                            "entity_type": collection,
                            "entity_id": _entity_id(entity),
                            "data": entity,
                        }
                    )
        rows.sort(
            key=lambda item: (
                str(item["document_id"]),
                str(item["entity_type"]),
                str(item["entity_id"]),
            )
        )
        return LiteratureFactSearchResponse(
            total=len(rows),
            offset=offset,
            limit=limit,
            items=rows[offset : offset + limit],
        )

    def analytics(self) -> dict[str, Any]:
        catalog = self.list_documents()
        by_type: Counter[str] = Counter()
        measurement_fields: Counter[str] = Counter()
        formulation_fields: Counter[str] = Counter()
        for _document_id, _artifact_dir, package in self._packages():
            document = package.get("document") or {}
            by_type[_enum_text(document.get("document_type"), "unknown")] += 1
            for item in package.get("measurements") or []:
                if isinstance(item, dict):
                    measurement_fields[_field_code(item)] += 1
            for item in package.get("formulation_facts") or []:
                if isinstance(item, dict):
                    formulation_fields[_field_code(item)] += 1
        return {
            "document_count": catalog.total,
            "entity_totals": catalog.totals,
            "documents_by_type": dict(sorted(by_type.items())),
            "measurement_fields": dict(measurement_fields.most_common()),
            "formulation_fields": dict(formulation_fields.most_common()),
        }

    def _packages(self) -> list[tuple[str, Path, dict[str, Any]]]:
        packages: list[tuple[str, Path, dict[str, Any]]] = []
        for mode in ("real", "mock-local"):
            mode_root = self.settings.literature_v2_stage3c_root / mode
            if not mode_root.is_dir():
                continue
            for document_root in sorted(path for path in mode_root.iterdir() if path.is_dir()):
                artifact_dir = _active_artifact_dir(document_root)
                if artifact_dir is None:
                    continue
                if not _catalog_stage3c_artifact_valid(document_root, artifact_dir):
                    continue
                package_path = artifact_dir / "normalized_document_package.json"
                try:
                    package = json.loads(package_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if not isinstance(package, dict):
                    continue
                document = package.get("document") or {}
                document_id = str(document.get("document_id") or document_root.name)
                packages.append((document_id, artifact_dir, package))
        # Prefer real over mock-local and keep one authoritative package per document.
        unique: dict[str, tuple[str, Path, dict[str, Any]]] = {}
        for item in reversed(packages):
            unique[item[0]] = item
        return sorted(unique.values(), key=lambda item: item[0])


def _active_artifact_dir(document_root: Path) -> Path | None:
    pointer = document_root / "stage3c_active_revision.json"
    if pointer.is_file():
        try:
            payload = json.loads(pointer.read_text(encoding="utf-8"))
            relative = payload.get("relative_path") or payload.get("active_artifact_dir")
            if isinstance(relative, str):
                candidate = (document_root / relative).resolve()
                if candidate.is_relative_to(document_root.resolve()) and (
                    candidate / "normalized_document_package.json"
                ).is_file():
                    return candidate
        except (OSError, ValueError):
            return None
        return None
    direct = document_root / "normalized_document_package.json"
    if direct.is_file():
        return document_root
    active = sorted(document_root.glob("revisions/*/active_artifacts"))
    matches = [path for path in active if (path / "normalized_document_package.json").is_file()]
    return matches[-1] if len(matches) == 1 else None


def _catalog_stage3c_artifact_valid(
    document_root: Path,
    artifact_dir: Path,
) -> bool:
    """Accept current Stage 3C artifacts or a hash-bound legacy Canary revision.

    Three human-reviewed Canary documents use the append-only
    ``canary-stage3c-validator-v1`` contract.  Those revisions predate four
    additive Stage 3C sidecars required by the current validator, but their
    active pointers freeze every artifact SHA.  Catalog reads may consume that
    older contract only when the pointer, complete file set, validator result,
    and document identity all still agree.  This is intentionally a read-only
    compatibility path; it never rewrites an upstream revision.
    """

    if validate_stage3c_artifact_set(artifact_dir).get("valid"):
        return True
    pointer_path = document_root / "stage3c_active_revision.json"
    validation_path = artifact_dir / "artifact_validation.json"
    package_path = artifact_dir / "normalized_document_package.json"
    required = {
        "artifact_manifest.json",
        "artifact_validation.json",
        "derived_feature_assessment.jsonl",
        "derived_feature_trace_audit.json",
        "normalization_records.jsonl",
        "normalized_document_package.json",
        "resume_proof.json",
        "stage3c_checkpoint.json",
        "stage3c_report.json",
    }
    if not pointer_path.is_file() or not required.issubset(
        {path.name for path in artifact_dir.iterdir() if path.is_file()}
    ):
        return False
    try:
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        package = json.loads(package_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return False
    if validation != {
        "issues": [],
        "status": "valid",
        "valid": True,
        "version": "canary-stage3c-validator-v1",
    }:
        return False
    document_id = str((package.get("document") or {}).get("document_id") or "")
    if document_id != document_root.name or pointer.get("document_id") != document_id:
        return False
    expected_hashes = pointer.get("active_artifact_hashes")
    if not isinstance(expected_hashes, dict) or set(expected_hashes) != {
        path.name for path in artifact_dir.iterdir() if path.is_file()
    }:
        return False
    actual_hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in artifact_dir.iterdir()
        if path.is_file()
    }
    return actual_hashes == expected_hashes


def _entity_id(entity: dict[str, Any]) -> str:
    for key in (
        "sample_id",
        "fact_id",
        "procedure_id",
        "procedure_step_id",
        "test_method_id",
        "measurement_id",
        "derived_feature_id",
        "series_id",
        "id",
    ):
        if entity.get(key):
            return str(entity[key])
    return ""


def _field_code(entity: dict[str, Any]) -> str:
    value = (
        entity.get("canonical_field_code")
        or entity.get("field_code")
        or entity.get("property_code")
        or "unmapped"
    )
    return _enum_text(value, "unmapped")


def _enum_text(value: Any, fallback: str) -> str:
    value = _legacy_mapping(value)
    if isinstance(value, dict):
        value = value.get("value") or value.get("raw_value")
    return str(value or fallback)


def _text(value: Any) -> str | None:
    value = _legacy_mapping(value)
    if isinstance(value, dict):
        value = value.get("value") or value.get("raw_value")
    return str(value) if value not in {None, ""} else None


def _legacy_mapping(value: Any) -> Any:
    """Read legacy Python-repr profile fields without executing artifact text."""

    if not isinstance(value, str) or not value.startswith("{'value':"):
        return value
    try:
        parsed = literal_eval(value)
    except (SyntaxError, ValueError):
        return value
    return parsed if isinstance(parsed, dict) else value
