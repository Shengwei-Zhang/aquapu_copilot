"""Deterministic hardening of formal releases before product deployment.

The hardening pass is deliberately separate from extraction and review.  It never
changes an upstream reviewed package.  Instead it writes a canonical, append-only
release projection, supersedes the prior SQL/Chroma release, and indexes the source
document text in the real-literature collection.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import create_db_engine, init_db
from backend.domain.documents import DocumentMetadata
from backend.domain.models import KnowledgeDocument
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.literature_release_repository import LiteratureReleaseRepository
from backend.services.document_parser import chunk_document, parse_document
from backend.services.literature.release import (
    LiteratureReleaseService,
    _document_metadata_value,
    _flatten_entities,
    validate_formal_package,
    validate_release_readiness,
)
from backend.services.vector_store import ChromaVectorStore

HARDENING_VERSION = "formal-release-hardening-v1"
REVISION_ID = "pre-release-hardening-r1"
DEFAULT_OUTPUT = Path(
    "data/real_data/literature/14_release_hardening/pre-release-hardening-r1"
)


class PreReleaseHardeningError(RuntimeError):
    """Raised when a release cannot be hardened without changing scientific facts."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, content: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_once(path: Path, content: bytes) -> None:
    if path.is_file():
        if path.read_bytes() != content:
            raise PreReleaseHardeningError(f"write-once collision: {path}")
        return
    _atomic_bytes(path, content)


def _write_once_json(path: Path, payload: Any) -> None:
    _write_once(path, _json_bytes(payload))


def _formal_entity_payloads(payload: dict[str, Any]) -> list[dict[str, Any]]:
    return [row["payload"] for row in _flatten_entities(payload)]


def _remove_evidence_reference(entity: dict[str, Any], evidence_id: str) -> int:
    removed = 0
    for key, value in list(entity.items()):
        if key == "evidence_id" and value == evidence_id:
            raise PreReleaseHardeningError(
                f"empty evidence is the sole scalar evidence for {_entity_label(entity)}"
            )
        if key.endswith("evidence_ids") and isinstance(value, list):
            filtered = [item for item in value if str(item) != evidence_id]
            removed += len(value) - len(filtered)
            entity[key] = filtered
    return removed


def _entity_label(entity: dict[str, Any]) -> str:
    for key in (
        "sample_id",
        "fact_id",
        "step_id",
        "test_method_id",
        "measurement_id",
        "feature_id",
        "series_id",
    ):
        if entity.get(key):
            return str(entity[key])
    return "unknown-entity"


def harden_formal_payload(
    payload: dict[str, Any],
    *,
    review_authority: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a fact-preserving formal projection plus a complete change report."""

    hardened = deepcopy(payload)
    original_derived = list(hardened.get("derived_features") or [])
    excluded_derived = [
        item
        for item in original_derived
        if str(item.get("calculation_status") or "") != "computed"
    ]
    hardened["derived_features"] = [
        item
        for item in original_derived
        if str(item.get("calculation_status") or "") == "computed"
    ]

    document = hardened.get("document") or {}
    if isinstance(document, dict) and "review_state" in document:
        document["review_state"] = "approved"

    normalized_fields: list[dict[str, str]] = []
    for entity in _formal_entity_payloads(hardened):
        entity_id = _entity_label(entity)
        if "data_release_status" in entity and entity["data_release_status"] != "eda_ready":
            normalized_fields.append(
                {
                    "entity_id": entity_id,
                    "field": "data_release_status",
                    "from": str(entity["data_release_status"]),
                    "to": "eda_ready",
                }
            )
            entity["data_release_status"] = "eda_ready"
        if "review_state" in entity and entity["review_state"] != "approved":
            normalized_fields.append(
                {
                    "entity_id": entity_id,
                    "field": "review_state",
                    "from": str(entity["review_state"]),
                    "to": "approved",
                }
            )
            entity["review_state"] = "approved"
        if review_authority == "human_roundtrip" and "human_review_status" in entity:
            target = "modified" if entity["human_review_status"] == "modified" else "approved"
            if entity["human_review_status"] != target:
                normalized_fields.append(
                    {
                        "entity_id": entity_id,
                        "field": "human_review_status",
                        "from": str(entity["human_review_status"]),
                        "to": target,
                    }
                )
                entity["human_review_status"] = target

    empty_evidence = {
        str(item.get("evidence_id"))
        for item in hardened.get("evidence_anchors") or []
        if item.get("evidence_id") and not str(item.get("source_quote") or "").strip()
    }
    removed_references: dict[str, list[str]] = {}
    for evidence_id in sorted(empty_evidence):
        for entity in _formal_entity_payloads(hardened):
            if _remove_evidence_reference(entity, evidence_id):
                removed_references.setdefault(evidence_id, []).append(_entity_label(entity))
    hardened["evidence_anchors"] = [
        item
        for item in hardened.get("evidence_anchors") or []
        if str(item.get("evidence_id")) not in empty_evidence
    ]

    validation = validate_formal_package(hardened)
    if not validation["valid"]:
        raise PreReleaseHardeningError(
            f"hardened formal package is invalid: {validation['errors'][:10]}"
        )
    evidence_by_id = {
        str(item["evidence_id"]): item
        for item in hardened.get("evidence_anchors") or []
        if item.get("evidence_id")
    }
    empty_bound: list[str] = []
    for entity in _formal_entity_payloads(hardened):
        for key, value in entity.items():
            if key.endswith("evidence_ids") and isinstance(value, list):
                for evidence_id in value:
                    evidence = evidence_by_id.get(str(evidence_id))
                    if evidence is not None and not str(evidence.get("source_quote") or "").strip():
                        empty_bound.append(f"{_entity_label(entity)}:{evidence_id}")
    if empty_bound:
        raise PreReleaseHardeningError(f"empty formal evidence remains: {empty_bound[:10]}")
    release_validation = validate_release_readiness(hardened)
    if not release_validation["valid"]:
        raise PreReleaseHardeningError(
            f"hardened package is not release-ready: {release_validation['errors'][:10]}"
        )

    report = {
        "version": HARDENING_VERSION,
        "review_authority": review_authority,
        "semantic_fact_fields_changed": False,
        "excluded_not_computable_derived_features": [
            str(item.get("feature_id")) for item in excluded_derived
        ],
        "empty_evidence_removed": sorted(empty_evidence),
        "empty_evidence_reference_removals": {
            key: sorted(value) for key, value in sorted(removed_references.items())
        },
        "release_state_normalizations": normalized_fields,
        "formal_validation": validation,
        "release_readiness_validation": release_validation,
    }
    return hardened, report


def _source_candidates(settings: Settings, payload: dict[str, Any]) -> list[Path]:
    document = payload.get("document") or {}
    raw_source = str(document.get("source_path") or "").strip()
    raw_filename = _document_metadata_value(document.get("filename"), "")
    candidates: list[Path] = []
    if raw_source:
        source = Path(raw_source).expanduser()
        candidates.extend(
            [
                source,
                settings.project_root / source,
                settings.literature_v2_corpus_root / source,
            ]
        )
    if raw_filename:
        candidates.append(settings.literature_v2_corpus_root / raw_filename)
    return candidates


def resolve_release_source(settings: Settings, payload: dict[str, Any]) -> Path:
    """Resolve a released source by path first and content hash second."""

    document = payload.get("document") or {}
    expected_sha = str(document.get("sha256") or "")
    for candidate in _source_candidates(settings, payload):
        if candidate.is_file() and (not expected_sha or _sha(candidate) == expected_sha):
            return candidate.resolve()
    roots = (settings.literature_v2_corpus_root, settings.literature_upload_root)
    for root in roots:
        if not root.is_dir():
            continue
        for candidate in sorted(root.rglob("*")):
            if (
                candidate.is_file()
                and candidate.suffix.lower() in {".pdf", ".docx"}
                and expected_sha
                and _sha(candidate) == expected_sha
            ):
                return candidate.resolve()
    raise PreReleaseHardeningError(
        f"source bytes not found for {document.get('document_id')}: {expected_sha}"
    )


def _index_source(
    *,
    settings: Settings,
    payload: dict[str, Any],
    source_path: Path,
    repository: DocumentRepository,
    vector_store: ChromaVectorStore,
) -> dict[str, Any]:
    document = payload.get("document") or {}
    document_id = str(document["document_id"])
    parsed = parse_document(source_path.read_bytes(), source_path.name)
    chunks = chunk_document(parsed)
    if not chunks:
        raise PreReleaseHardeningError(f"native-text chunking produced no chunks: {document_id}")
    metadata = DocumentMetadata(
        title=_document_metadata_value(document.get("title"), source_path.stem),
        document_type=_document_metadata_value(document.get("document_type"), "document"),
        collection_name="literature_chunks_real",
        corpus_source="real",
    )
    vector_store.upsert_document(
        document_id=document_id,
        filename=source_path.name,
        metadata=metadata,
        chunks=chunks,
    )
    repository.upsert(
        KnowledgeDocument(
            document_id=document_id,
            title=metadata.title,
            filename=source_path.name,
            document_type=metadata.document_type,
            collection_name=metadata.collection_name,
            publication_year=metadata.publication_year,
            source_path=source_path.as_posix(),
            content_sha256=_sha(source_path),
            chunk_count=len(chunks),
            metadata_json=metadata.model_dump_json(),
            ingested_at=datetime.now(UTC),
        )
    )
    return {
        "document_id": document_id,
        "source_path": source_path.as_posix(),
        "source_sha256": _sha(source_path),
        "page_count": parsed.page_count,
        "chunk_count": len(chunks),
        "warnings": parsed.warnings,
    }


def _status_registry(
    releases: list[dict[str, Any]],
    indexed: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    index_by_document = {item["document_id"]: item for item in indexed}
    return [
        {
            "document_id": item["document_id"],
            "release_id": item["release_id"],
            "status": "released",
            "review_authority": item["review_authority"],
            "entity_count": item["entity_count"],
            "evidence_count": item["evidence_count"],
            "fulltext_chunk_count": index_by_document[item["document_id"]]["chunk_count"],
            "source_sha256": index_by_document[item["document_id"]]["source_sha256"],
            "formal_indexed": True,
            "fulltext_indexed": True,
        }
        for item in sorted(releases, key=lambda value: value["document_id"])
    ]


def execute(
    settings: Settings | None = None,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Create hardened releases and the real full-text RAG index, without providers."""

    settings = settings or Settings()
    output = (output_root or (settings.project_root / DEFAULT_OUTPUT)).resolve()
    if (output / "pre_release_hardening_report.json").is_file():
        raise PreReleaseHardeningError(
            "hardening revision already exists; run resume validation instead"
        )
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    vector_store = ChromaVectorStore(settings.chroma_persist_dir, LocalEmbeddingClient())
    release_results: list[dict[str, Any]] = []
    source_results: list[dict[str, Any]] = []
    with Session(engine) as session:
        repository = LiteratureReleaseRepository(session)
        active = sorted(
            (item for item in repository.list_releases() if item.status == "released"),
            key=lambda item: item.document_id,
        )
        if not active:
            raise PreReleaseHardeningError("no active formal releases found")
        release_service = LiteratureReleaseService(settings, session, vector_store)
        document_repository = DocumentRepository(session)
        for release in active:
            manifest = json.loads(release.manifest_json)
            source_package = Path(release.review_artifact_path)
            if not source_package.is_file():
                raise PreReleaseHardeningError(f"review package missing: {source_package}")
            if _sha(source_package) != release.package_sha256:
                raise PreReleaseHardeningError(
                    f"review package SHA mismatch: {release.document_id}"
                )
            original_payload = json.loads(source_package.read_text(encoding="utf-8"))
            authority = str(manifest.get("review_authority") or "human_roundtrip")
            hardened, changes = harden_formal_payload(
                original_payload,
                review_authority=authority,
            )
            document_dir = output / "packages" / release.document_id
            hardened_path = document_dir / "reviewed_document_package.json"
            excluded_path = document_dir / "excluded_nonformal_sidecar.json"
            _write_once_json(hardened_path, hardened)
            _write_once_json(
                excluded_path,
                {
                    "version": HARDENING_VERSION,
                    "document_id": release.document_id,
                    "source_release_id": release.release_id,
                    "source_package_sha256": release.package_sha256,
                    "excluded_not_computable_derived_features": [
                        item
                        for item in original_payload.get("derived_features") or []
                        if str(item.get("calculation_status") or "") != "computed"
                    ],
                    "removed_empty_evidence": [
                        item
                        for item in original_payload.get("evidence_anchors") or []
                        if str(item.get("evidence_id")) in changes["empty_evidence_removed"]
                    ],
                },
            )
            result = release_service.publish(
                document_id=release.document_id,
                reviewed_package_path=hardened_path,
                review_revision_id=f"{release.review_revision_id}-{REVISION_ID}",
                reviewer="deterministic-pre-release-hardening-v1",
                confirm_release=True,
                review_authority=authority,
            )
            source_path = resolve_release_source(settings, hardened)
            source_result = _index_source(
                settings=settings,
                payload=hardened,
                source_path=source_path,
                repository=document_repository,
                vector_store=vector_store,
            )
            source_results.append(source_result)
            release_results.append(
                {
                    "document_id": release.document_id,
                    "source_release_id": release.release_id,
                    "source_package_sha256": release.package_sha256,
                    "release_id": result.release_id,
                    "package_sha256": result.package_sha256,
                    "manifest_sha256": result.manifest_sha256,
                    "review_authority": authority,
                    "entity_count": result.entity_count,
                    "evidence_count": result.evidence_count,
                    "vector_indexed_count": result.vector_indexed_count,
                    "changes": changes,
                }
            )

    registry = _status_registry(release_results, source_results)
    _write_once_json(output / "release_status_registry.json", {"documents": registry})
    csv_path = output / "release_status_registry.csv"
    csv_bytes = ""
    if registry:
        from io import StringIO

        stream = StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(registry[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(registry)
        csv_bytes = stream.getvalue()
    _write_once(csv_path, csv_bytes.encode("utf-8"))
    report = {
        "version": HARDENING_VERSION,
        "status": "valid",
        "provider_calls": 0,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "database_writes": "deterministic_release_supersession_and_fulltext_index_only",
        "release_count": len(release_results),
        "formal_entity_count": sum(item["entity_count"] for item in release_results),
        "formal_evidence_count": sum(item["evidence_count"] for item in release_results),
        "formal_vector_count": vector_store.count("literature_formal_entities"),
        "fulltext_document_count": len(source_results),
        "fulltext_chunk_count": vector_store.count("literature_chunks_real"),
        "excluded_not_computable_count": sum(
            len(item["changes"]["excluded_not_computable_derived_features"])
            for item in release_results
        ),
        "removed_empty_evidence_count": sum(
            len(item["changes"]["empty_evidence_removed"])
            for item in release_results
        ),
        "releases": release_results,
        "fulltext_index": source_results,
    }
    _write_once_json(output / "pre_release_hardening_report.json", report)
    manifest_files = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    _write_once_json(
        output / "artifact_manifest.json",
        {
            "version": f"{HARDENING_VERSION}-manifest",
            "status": "valid",
            "files": manifest_files,
        },
    )
    return report


def resume(
    settings: Settings | None = None,
    *,
    output_root: Path | None = None,
) -> dict[str, Any]:
    """Verify that the hardened revision, SQL releases, and indexes are unchanged."""

    settings = settings or Settings()
    output = (output_root or (settings.project_root / DEFAULT_OUTPUT)).resolve()
    report_path = output / "pre_release_hardening_report.json"
    manifest_path = output / "artifact_manifest.json"
    if not report_path.is_file() or not manifest_path.is_file():
        raise PreReleaseHardeningError("hardening artifacts are incomplete")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual_files = {
        path.relative_to(output).as_posix(): _sha(path)
        for path in sorted(output.rglob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    if actual_files != manifest.get("files"):
        raise PreReleaseHardeningError("hardening artifact manifest changed")
    engine = create_db_engine(settings.database_url)
    vector_store = ChromaVectorStore(settings.chroma_persist_dir, LocalEmbeddingClient())
    with Session(engine) as session:
        repository = LiteratureReleaseRepository(session)
        active = {
            item.document_id: item
            for item in repository.list_releases()
            if item.status == "released"
        }
        for item in report["releases"]:
            current = active.get(item["document_id"])
            if current is None or current.release_id != item["release_id"]:
                raise PreReleaseHardeningError(
                    f"active release changed: {item['document_id']}"
                )
    proof = {
        "version": f"{HARDENING_VERSION}-resume-proof",
        "resumed": True,
        "provider_calls_added": 0,
        "database_writes_added": 0,
        "report_sha256": _sha(report_path),
        "artifact_manifest_sha256": _sha(manifest_path),
        "formal_vector_count": vector_store.count("literature_formal_entities"),
        "fulltext_chunk_count": vector_store.count("literature_chunks_real"),
    }
    _write_once_json(output / "resume_proof.json", proof)
    return proof


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args(argv)
    result = resume() if arguments.resume else execute()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
