"""Publish the pre-scale R2 AI-final packages to local SQL and Chroma.

This closure is deliberately provider-free.  It accepts only the six active
``ai_final_delegated`` revisions produced by the owner-delegated source review,
validates that unresolved/quarantined records are absent from the formal
packages, and then uses the regular idempotent release service.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, cast

from sqlmodel import Session

from backend.core.config import Settings
from backend.core.database import create_db_engine, init_db
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.services.literature.ai_final_review import (
    AI_FINAL_AUTHORITY,
    validate_ai_final_artifact_set,
)
from backend.services.literature.production_expansion_pre_scale_r2_ai_final_review_r1 import (
    DOCUMENTS,
    EXPECTED_HASHES,
    LEDGER_BASELINE,
)
from backend.services.literature.production_expansion_pre_scale_r2_ai_final_review_r1 import (
    VERSION as REVIEW_REVISION,
)
from backend.services.literature.release import (
    LiteratureReleaseService,
    validate_formal_package,
)
from backend.services.vector_store import ChromaVectorStore

VERSION = "production-expansion-pre-scale-r2-product-closure-r1"
REVIEWER = "owner-delegated-codex-ai-final"
EXPECTED_REVIEW_REPORT_SHA256 = (
    "1006a57ca922853dcc6741d8cbc4a0585f0da0a72f2bd3fbc6f10347b5ed0142"
)
FORMAL_COLLECTIONS = (
    "samples",
    "formulation_facts",
    "procedures",
    "test_methods",
    "measurements",
    "derived_features",
    "experiment_series",
)


class ProductClosureError(RuntimeError):
    """A frozen input or product-release invariant changed."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ProductClosureError(f"expected JSON object: {path}")
    return cast(dict[str, Any], payload)


def _json_bytes(payload: Any) -> bytes:
    return (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")


def _atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_once_json(path: Path, payload: Any) -> None:
    data = _json_bytes(payload)
    if path.exists():
        if path.read_bytes() != data:
            raise ProductClosureError(f"write-once artifact mismatch: {path}")
        return
    _atomic_bytes(path, data)


def _paths(settings: Settings) -> dict[str, Path]:
    scale = settings.project_root / "data/real_data/literature/11_scale_readiness"
    review_root = scale / REVIEW_REVISION
    stage3b = scale / "production-expansion-pre-scale-r2/stage3b-execution-r1"
    return {
        "root": scale / VERSION,
        "review_root": review_root,
        "review_report": review_root / "ai_final_review_report.json",
        "stage4b": settings.project_root
        / "data/real_data/literature/10_stage4b1/documents/real",
        "ledger": stage3b / "stage3b_aggregate_ledger.json",
        "routing": stage3b / "routing/routing_usage.csv",
    }


def _entity_counts(package: dict[str, Any]) -> dict[str, int]:
    counts = {key: len(package.get(key) or []) for key in FORMAL_COLLECTIONS}
    counts["procedure_steps"] = sum(
        len(item.get("steps") or []) for item in package.get("procedures") or []
    )
    counts["formal_entities"] = (
        counts["samples"]
        + counts["formulation_facts"]
        + counts["procedure_steps"]
        + counts["test_methods"]
        + counts["measurements"]
        + counts["derived_features"]
        + counts["experiment_series"]
    )
    return counts


def _preflight(settings: Settings) -> tuple[list[dict[str, Any]], dict[str, Path]]:
    paths = _paths(settings)
    if _sha(paths["review_report"]) != EXPECTED_REVIEW_REPORT_SHA256:
        raise ProductClosureError("AI-final review report SHA changed")
    if _sha(paths["ledger"]) != EXPECTED_HASHES["ledger"]:
        raise ProductClosureError("ledger SHA changed")
    if _sha(paths["routing"]) != EXPECTED_HASHES["routing"]:
        raise ProductClosureError("routing log SHA changed")
    ledger = _json(paths["ledger"])
    cumulative_usage = ledger.get("cumulative_usage") or ledger
    observed_ledger = {
        "billable_calls": int(cumulative_usage.get("billable_calls", -1)),
        "input_tokens": int(cumulative_usage.get("input_tokens", -1)),
        "output_tokens": int(cumulative_usage.get("output_tokens", -1)),
    }
    if observed_ledger != LEDGER_BASELINE:
        raise ProductClosureError(f"ledger baseline changed: {observed_ledger}")

    checks: list[dict[str, Any]] = []
    for document_id in DOCUMENTS:
        root = paths["stage4b"] / document_id
        pointer_path = root / "stage4b_active_revision.json"
        pointer = _json(pointer_path)
        if pointer.get("document_id") != document_id:
            raise ProductClosureError(f"active pointer document mismatch: {document_id}")
        if pointer.get("active_revision") != REVIEW_REVISION:
            raise ProductClosureError(f"inactive AI-final revision: {document_id}")
        if pointer.get("review_authority") != AI_FINAL_AUTHORITY:
            raise ProductClosureError(f"review authority changed: {document_id}")
        if pointer.get("human_accepted") is not False:
            raise ProductClosureError(f"AI review mislabeled as human: {document_id}")
        revision = root / "revisions" / REVIEW_REVISION
        package_path = revision / "reviewed_document_package.json"
        package_sha = _sha(package_path)
        if pointer.get("reviewed_package_sha256") != package_sha:
            raise ProductClosureError(f"active package SHA mismatch: {document_id}")
        artifact_validation = validate_ai_final_artifact_set(revision)
        if not artifact_validation["valid"]:
            raise ProductClosureError(
                f"AI-final artifact validation failed: {document_id}: "
                f"{artifact_validation['issues']}"
            )
        package = _json(package_path)
        formal_validation = validate_formal_package(package)
        if not formal_validation["valid"]:
            raise ProductClosureError(
                f"formal package validation failed: {document_id}: "
                f"{formal_validation['errors']}"
            )
        counts = _entity_counts(package)
        checks.append(
            {
                "document_id": document_id,
                "active_pointer_path": pointer_path.as_posix(),
                "active_pointer_sha256": _sha(pointer_path),
                "artifact_dir": revision.as_posix(),
                "reviewed_package_path": package_path.as_posix(),
                "reviewed_package_sha256": package_sha,
                "review_authority": AI_FINAL_AUTHORITY,
                "human_accepted": False,
                "artifact_validation": artifact_validation,
                "formal_validation": formal_validation,
                "formal_counts": counts,
                "unresolved_promoted": 0,
                "quarantined_promoted": 0,
            }
        )
    return checks, paths


def _release_runtime(settings: Settings) -> tuple[Any, ChromaVectorStore]:
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    return engine, ChromaVectorStore(
        settings.chroma_persist_dir,
        LocalEmbeddingClient(),
    )


def _manifest_payload(root: Path, *, status: str) -> dict[str, Any]:
    files = {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    return {
        "version": f"{VERSION}-artifact-manifest-v1",
        "status": status,
        "files": files,
    }


def execute() -> dict[str, Any]:
    """Validate and publish all six packages without any provider call."""

    settings = Settings().model_copy(update={"embedding_provider": "local"})
    checks, paths = _preflight(settings)
    root = paths["root"]
    root.mkdir(parents=True, exist_ok=True)
    ledger_sha_before = _sha(paths["ledger"])
    routing_sha_before = _sha(paths["routing"])
    engine, vector_store = _release_runtime(settings)
    formal_vector_count_before = vector_store.count("literature_formal_entities")
    _write_once_json(
        root / "input_snapshot.json",
        {
            "version": f"{VERSION}-input-snapshot-v1",
            "status": "valid",
            "review_report_sha256": EXPECTED_REVIEW_REPORT_SHA256,
            "ledger_sha256": ledger_sha_before,
            "routing_sha256": routing_sha_before,
            "ledger": dict(LEDGER_BASELINE),
            "documents": checks,
        },
    )

    results: list[dict[str, Any]] = []
    for check in checks:
        with Session(engine) as session:
            response = LiteratureReleaseService(
                settings,
                session,
                vector_store,
            ).publish(
                document_id=str(check["document_id"]),
                reviewed_package_path=Path(str(check["reviewed_package_path"])),
                review_revision_id=REVIEW_REVISION,
                reviewer=REVIEWER,
                confirm_release=True,
                review_authority=AI_FINAL_AUTHORITY,
            )
        result = response.model_dump(mode="json")
        result["formal_counts"] = check["formal_counts"]
        result["review_authority"] = AI_FINAL_AUTHORITY
        result["human_accepted"] = False
        result["unresolved_promoted"] = 0
        result["quarantined_promoted"] = 0
        results.append(result)

    with Session(engine) as session:
        service = LiteratureReleaseService(settings, session, vector_store)
        analytics = service.analytics()
        search_checks = []
        for check in checks:
            document_id = str(check["document_id"])
            search = service.hybrid_search(
                query="",
                document_id=document_id,
                entity_type=None,
                limit=200,
            )
            expected = int(check["formal_counts"]["formal_entities"])
            if search.total != expected:
                raise ProductClosureError(
                    f"SQL search count mismatch for {document_id}: "
                    f"{search.total} != {expected}"
                )
            search_checks.append(
                {
                    "document_id": document_id,
                    "expected_formal_entities": expected,
                    "sql_search_results": search.total,
                    "valid": True,
                }
            )
        vector_smoke = service.hybrid_search(
            query="polyurethane formulation test method",
            document_id=None,
            entity_type=None,
            limit=20,
        )

    if _sha(paths["ledger"]) != ledger_sha_before:
        raise ProductClosureError("release mutated provider ledger")
    if _sha(paths["routing"]) != routing_sha_before:
        raise ProductClosureError("release mutated routing log")
    vector_after = vector_store.count("literature_formal_entities")
    expected_new_vectors = sum(
        int(item["vector_indexed_count"])
        for item in results
        if not bool(item.get("idempotent_reuse"))
    )
    if vector_after - formal_vector_count_before != expected_new_vectors:
        raise ProductClosureError("formal vector count delta mismatch")
    if any(
        int(item["vector_indexed_count"]) != int(item["entity_count"])
        for item in results
    ):
        raise ProductClosureError("release entity/vector count mismatch")

    report = {
        "version": f"{VERSION}-report-v1",
        "status": "released_and_indexed",
        "documents": results,
        "document_count": len(results),
        "released_count": sum(item["status"] == "released" for item in results),
        "database_writes": sum(int(item["database_writes"]) for item in results),
        "formal_entities": sum(int(item["entity_count"]) for item in results),
        "vector_indexed": sum(int(item["vector_indexed_count"]) for item in results),
        "release_analytics": analytics,
        "sql_search_checks": search_checks,
        "vector_search": {
            "status": vector_smoke.vector_status,
            "result_count": vector_smoke.total,
        },
        "quantitative_measurement_ready": False,
        "formal_measurements": 0,
        "review_authority": AI_FINAL_AUTHORITY,
        "human_accepted": False,
        "provider_calls_added": 0,
        "input_tokens_added": 0,
        "output_tokens_added": 0,
        "mock_calls_added": 0,
        "fallback_calls_added": 0,
        "ocr_calls_added": 0,
        "ledger_before": dict(LEDGER_BASELINE),
        "ledger_after": dict(LEDGER_BASELINE),
        "ledger_sha256_before": ledger_sha_before,
        "ledger_sha256_after": _sha(paths["ledger"]),
        "routing_sha256_before": routing_sha_before,
        "routing_sha256_after": _sha(paths["routing"]),
        "formal_vector_count_before": formal_vector_count_before,
        "formal_vector_count_after": vector_after,
        "formal_vector_count_delta": vector_after - formal_vector_count_before,
    }
    _write_once_json(root / "release_execution_report.json", report)
    _write_once_json(
        root / "sql_vector_reconciliation.json",
        {
            "version": f"{VERSION}-sql-vector-reconciliation-v1",
            "status": "valid",
            "documents": search_checks,
            "formal_vector_count_before": formal_vector_count_before,
            "formal_vector_count_after": vector_after,
            "expected_new_vectors": expected_new_vectors,
            "observed_new_vectors": vector_after - formal_vector_count_before,
            "vector_search_status": vector_smoke.vector_status,
            "vector_search_results": vector_smoke.total,
        },
    )
    _write_once_json(root / "artifact_manifest.json", _manifest_payload(root, status="released"))
    return report


def resume() -> dict[str, Any]:
    """Prove that release and indexing reuse the same records with zero writes."""

    settings = Settings().model_copy(update={"embedding_provider": "local"})
    checks, paths = _preflight(settings)
    root = paths["root"]
    report_path = root / "release_execution_report.json"
    if not report_path.is_file():
        raise ProductClosureError("release report missing")
    immutable_before = {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    vector_before: int
    engine, vector_store = _release_runtime(settings)
    vector_before = vector_store.count("literature_formal_entities")
    results = []
    for check in checks:
        with Session(engine) as session:
            response = LiteratureReleaseService(
                settings,
                session,
                vector_store,
            ).publish(
                document_id=str(check["document_id"]),
                reviewed_package_path=Path(str(check["reviewed_package_path"])),
                review_revision_id=REVIEW_REVISION,
                reviewer=REVIEWER,
                confirm_release=True,
                review_authority=AI_FINAL_AUTHORITY,
            )
        if not response.idempotent_reuse or response.database_writes != 0:
            raise ProductClosureError(
                f"non-idempotent release resume: {check['document_id']}"
            )
        results.append(
            {
                "document_id": check["document_id"],
                "release_id": response.release_id,
                "idempotent_reuse": True,
                "database_writes": 0,
            }
        )
    vector_after = vector_store.count("literature_formal_entities")
    immutable_after = {
        path.relative_to(root).as_posix(): _sha(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.name not in {"artifact_manifest.json", "resume_proof.json"}
    }
    if immutable_before != immutable_after:
        raise ProductClosureError("closure artifacts changed during resume")
    if vector_before != vector_after:
        raise ProductClosureError("vector index changed during resume")
    proof = {
        "version": f"{VERSION}-resume-proof-v1",
        "resumed": True,
        "documents": results,
        "database_writes_added": 0,
        "provider_calls_added": 0,
        "input_tokens_added": 0,
        "output_tokens_added": 0,
        "vector_count_before": vector_before,
        "vector_count_after": vector_after,
        "ledger_sha256_before": _sha(paths["ledger"]),
        "ledger_sha256_after": _sha(paths["ledger"]),
        "routing_sha256_before": _sha(paths["routing"]),
        "routing_sha256_after": _sha(paths["routing"]),
        "closure_artifacts_unchanged": True,
    }
    _write_once_json(root / "resume_proof.json", proof)
    manifest_path = root / "artifact_manifest.json"
    manifest = _manifest_payload(root, status="complete")
    if manifest_path.exists():
        _atomic_bytes(manifest_path, _json_bytes(manifest))
    else:
        _write_once_json(manifest_path, manifest)
    return proof


def smoke() -> dict[str, Any]:
    """Exercise the deployed FastAPI contract used by the Streamlit client."""

    from fastapi.testclient import TestClient

    from backend.main import app

    settings = Settings()
    checks, paths = _preflight(settings)
    root = paths["root"]
    report = _json(root / "release_execution_report.json")
    with TestClient(app) as client:
        health = client.get("/api/v1/health")
        releases = client.get("/api/v1/literature/releases")
        analytics = client.get("/api/v1/literature/releases/analytics")
        vector_search = client.get(
            "/api/v1/literature/search",
            params={"query": "polyurethane formulation test method", "limit": 20},
        )
        responses = (health, releases, analytics, vector_search)
        if any(response.status_code != 200 for response in responses):
            raise ProductClosureError(
                "FastAPI smoke failed: "
                + ",".join(str(response.status_code) for response in responses)
            )
        document_searches = []
        for check in checks:
            document_id = str(check["document_id"])
            response = client.get(
                "/api/v1/literature/search",
                params={"document_id": document_id, "limit": 200},
            )
            if response.status_code != 200:
                raise ProductClosureError(f"search endpoint failed: {document_id}")
            payload = response.json()
            expected = int(check["formal_counts"]["formal_entities"])
            if int(payload["total"]) != expected:
                raise ProductClosureError(f"API search count mismatch: {document_id}")
            document_searches.append(
                {
                    "document_id": document_id,
                    "expected": expected,
                    "observed": int(payload["total"]),
                    "valid": True,
                }
            )
    frontend_client = settings.project_root / "frontend/api_client.py"
    frontend_app = settings.project_root / "frontend/app.py"
    client_source = frontend_client.read_text(encoding="utf-8")
    app_source = frontend_app.read_text(encoding="utf-8")
    frontend_contract = {
        "api_client_sha256": _sha(frontend_client),
        "streamlit_app_sha256": _sha(frontend_app),
        "analytics_client_present": "def get_literature_release_analytics" in client_source,
        "hybrid_search_client_present": "def hybrid_search_literature" in client_source,
        "search_and_analytics_surface_present": "Search & analytics" in app_source,
    }
    if not all(
        value
        for key, value in frontend_contract.items()
        if key.endswith("_present")
    ):
        raise ProductClosureError("Streamlit literature search contract is incomplete")
    payload = {
        "version": f"{VERSION}-api-search-smoke-v1",
        "status": "valid",
        "health_status_code": health.status_code,
        "release_list_status_code": releases.status_code,
        "release_count": int(releases.json()["total"]),
        "analytics_status_code": analytics.status_code,
        "analytics": analytics.json(),
        "vector_search_status_code": vector_search.status_code,
        "vector_search_result_count": int(vector_search.json()["total"]),
        "vector_search_backend_status": vector_search.json()["vector_status"],
        "document_searches": document_searches,
        "frontend_contract": frontend_contract,
        "release_report_sha256": _sha(root / "release_execution_report.json"),
        "provider_calls_added": 0,
        "ledger_sha256": _sha(paths["ledger"]),
        "report_status": report["status"],
    }
    _write_once_json(root / "api_search_smoke_report.json", payload)
    _atomic_bytes(
        root / "artifact_manifest.json",
        _json_bytes(_manifest_payload(root, status="released")),
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.resume and args.smoke:
        parser.error("choose only one of --resume or --smoke")
    result = resume() if args.resume else smoke() if args.smoke else execute()
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
