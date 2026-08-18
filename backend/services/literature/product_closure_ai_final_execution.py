"""Execute the owner-approved product-closure AI-final review plan.

This module is intentionally narrow: it accepts one content-addressed plan,
reviews only the five frozen Stage 4A workbooks, and then publishes the
validated formal packages to SQL and the local Chroma index.  It is safe to
resume because the underlying review service checkpoints every successful
batch and all closure records are content addressed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from sqlmodel import Session

from backend.core.config import PROJECT_ROOT, Settings
from backend.core.database import create_db_engine, init_db
from backend.domain.literature_jobs import (
    LiteratureAIFinalReviewRequest,
    LiteratureJobBudget,
)
from backend.llm.local_embedding import LocalEmbeddingClient
from backend.services.literature.ai_final_review import (
    AI_FINAL_AUTHORITY,
    LiteratureAIFinalReviewService,
    validate_ai_final_artifact_set,
)
from backend.services.literature.release import LiteratureReleaseService
from backend.services.vector_store import ChromaVectorStore

PLAN_RELATIVE_PATH = Path(
    "data/real_data/literature/11_scale_readiness/product_closure_r1/"
    "pending_ai_final_execution_plan.json"
)
APPROVED_PLAN_SHA256 = (
    "0982f41f520a5b6b7512f08ad76d05e8688db566d6f704b5b217584124b2fa49"
)
EXPECTED_DOCUMENT_IDS = (
    "LIT-75B95F7E59B0",
    "LIT-839AB8306AF0",
    "LIT-9F629C04BE48",
    "LIT-C4E98A769737",
    "PAT-EC67F2823834",
)


@dataclass(frozen=True)
class DocumentBudget:
    max_billable_calls: int
    max_input_tokens: int
    max_output_tokens: int


DOCUMENT_BUDGETS = {
    "LIT-75B95F7E59B0": DocumentBudget(18, 600_000, 150_000),
    "LIT-839AB8306AF0": DocumentBudget(8, 250_000, 80_000),
    "LIT-9F629C04BE48": DocumentBudget(11, 350_000, 110_000),
    "LIT-C4E98A769737": DocumentBudget(8, 250_000, 80_000),
    "PAT-EC67F2823834": DocumentBudget(19, 550_000, 230_000),
}


class ProductClosureExecutionError(RuntimeError):
    """A frozen-contract or aggregate-budget error."""


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, sort_keys=True, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        Path(temporary).unlink(missing_ok=True)
        raise


def _write_once_json(path: Path, payload: Any) -> None:
    serialized = (
        json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    ).encode("utf-8")
    if path.is_file():
        if path.read_bytes() != serialized:
            raise ProductClosureExecutionError(f"write-once collision: {path}")
        return
    _atomic_json(path, payload)


def _aggregate_budget(plan: dict[str, Any]) -> dict[str, int]:
    aggregate = plan.get("aggregate") or {}
    return {
        "max_billable_calls": int(aggregate["max_additional_billable_calls"]),
        "max_input_tokens": int(aggregate["max_additional_input_tokens"]),
        "max_output_tokens": int(aggregate["max_additional_output_tokens"]),
    }


def _preflight(
    *, settings: Settings, plan_path: Path, plan: dict[str, Any]
) -> list[dict[str, Any]]:
    if _sha(plan_path) != APPROVED_PLAN_SHA256:
        raise ProductClosureExecutionError("approved plan SHA changed")
    documents = list(plan.get("documents") or [])
    if tuple(item.get("document_id") for item in documents) != EXPECTED_DOCUMENT_IDS:
        raise ProductClosureExecutionError("approved document order or scope changed")
    if _aggregate_budget(plan) != {
        "max_billable_calls": 64,
        "max_input_tokens": 2_000_000,
        "max_output_tokens": 650_000,
    }:
        raise ProductClosureExecutionError("approved aggregate budget changed")
    if {key: asdict(value) for key, value in DOCUMENT_BUDGETS.items()} and (
        sum(value.max_billable_calls for value in DOCUMENT_BUDGETS.values()) != 64
        or sum(value.max_input_tokens for value in DOCUMENT_BUDGETS.values()) != 2_000_000
        or sum(value.max_output_tokens for value in DOCUMENT_BUDGETS.values()) != 650_000
    ):
        raise ProductClosureExecutionError("per-document budgets do not sum to approval")
    if not settings.deepseek_api_key:
        raise ProductClosureExecutionError("DeepSeek API key is not configured")

    service = LiteratureAIFinalReviewService(settings)
    checks: list[dict[str, Any]] = []
    for frozen in documents:
        document_id = str(frozen["document_id"])
        root = settings.literature_v2_stage4b_root / "real" / document_id
        if (root / "run.lock").exists():
            raise ProductClosureExecutionError(f"active run.lock: {document_id}")
        context = service.roundtrip._context(document_id)
        source_path = settings.project_root / context["package"].document.source_path
        actual = {
            "source_sha256": _sha(source_path),
            "stage3c_package_sha256": _sha(
                context["stage3c"] / "normalized_document_package.json"
            ),
            "stage4a_workbook_sha256": _sha(context["reference"]),
        }
        expected = {
            key: str(frozen[key])
            for key in (
                "source_sha256",
                "stage3c_package_sha256",
                "stage4a_workbook_sha256",
            )
        }
        if actual != expected:
            raise ProductClosureExecutionError(
                f"frozen input mismatch for {document_id}: {actual} != {expected}"
            )
        checks.append(
            {
                "document_id": document_id,
                "source_path": source_path.as_posix(),
                "hashes": actual,
                "review_rows": int(frozen["formal_review_rows"]),
                "formal_calls": int(frozen["max_formal_calls"]),
                "budget": asdict(DOCUMENT_BUDGETS[document_id]),
                "valid": True,
            }
        )
    return checks


def execute() -> dict[str, Any]:
    """Run or resume the frozen review, release, and indexing graph."""

    base_settings = Settings()
    settings = base_settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "embedding_provider": "local",
            "deepseek_allow_model_fallback": False,
        }
    )
    plan_path = PROJECT_ROOT / PLAN_RELATIVE_PATH
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    checks = _preflight(settings=settings, plan_path=plan_path, plan=plan)
    execution_root = plan_path.parent / f"ai_final_execution_{APPROVED_PLAN_SHA256[:16]}"
    execution_root.mkdir(parents=True, exist_ok=True)
    approval = {
        "version": "product-closure-ai-final-execution-approval-v1",
        "status": "approved",
        "approved_plan_sha256": APPROVED_PLAN_SHA256,
        "approved_document_ids": list(EXPECTED_DOCUMENT_IDS),
        "approved_budget": _aggregate_budget(plan),
        "per_document_budgets": {
            key: asdict(value) for key, value in DOCUMENT_BUDGETS.items()
        },
        "authorization_scope": "frozen_stage4a_local_review_context_only",
        "delegated_final_reviewer": "DeepSeek",
        "publish_and_index_authorized": True,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
    }
    _write_once_json(execution_root / "execution_approval.json", approval)
    _write_once_json(
        execution_root / "preflight.json",
        {
            "version": "product-closure-ai-final-preflight-v1",
            "valid": True,
            "plan_sha256": APPROVED_PLAN_SHA256,
            "checks": checks,
        },
    )

    engine = create_db_engine(settings.database_url)
    init_db(engine)
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir, LocalEmbeddingClient()
    )
    document_results: list[dict[str, Any]] = []
    completed_usage = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}
    aggregate_limits = _aggregate_budget(plan)

    for frozen, check in zip(plan["documents"], checks, strict=True):
        document_id = str(frozen["document_id"])
        per_document = DOCUMENT_BUDGETS[document_id]
        runtime_root = execution_root / "runtime" / document_id
        document_settings = settings.model_copy(
            update={
                "deepseek_routing_cache_dir": runtime_root / "cache",
                "deepseek_routing_usage_path": runtime_root / "routing_usage.csv",
                "deepseek_routing_report_json_path": runtime_root / "routing_report.json",
                "deepseek_routing_report_markdown_path": runtime_root / "routing_report.md",
            }
        )
        service = LiteratureAIFinalReviewService(document_settings)
        latest = {"billable_calls": 0, "input_tokens": 0, "output_tokens": 0}

        def on_usage(
            snapshot: dict[str, int],
            *,
            _latest: dict[str, int] = latest,
            _document_id: str = document_id,
        ) -> None:
            for key in _latest:
                _latest[key] = int(snapshot.get(key, 0))
            aggregate = {
                key: completed_usage[key] + _latest[key]
                for key in completed_usage
            }
            if any(
                aggregate[key] > aggregate_limits[f"max_{key}"]
                for key in aggregate
            ):
                raise ProductClosureExecutionError("aggregate approved budget exceeded")
            _atomic_json(
                execution_root / "live_usage.json",
                {
                    "active_document_id": _document_id,
                    "completed_usage": completed_usage,
                    "active_document_usage": _latest,
                    "aggregate_usage": aggregate,
                    "aggregate_limits": aggregate_limits,
                },
            )

        try:
            job = SimpleNamespace(
                document_id=document_id,
                native_text=True,
                ocr_blocking_page_count=0,
                source_path=check["source_path"],
            )
            review = service.execute(
                job=job,
                request=LiteratureAIFinalReviewRequest(
                    confirm_ai_final_review=True,
                    minimum_confidence=float(plan.get("minimum_confidence") or 0.8),
                    budget=LiteratureJobBudget(**asdict(per_document)),
                ),
                on_usage=on_usage,
                initial_usage={},
                budget_is_cumulative=False,
            )
            reviewed_package, revision_id, authority = service.active_reviewed_package(
                document_id
            )
            validation = validate_ai_final_artifact_set(reviewed_package.parent)
            if not validation["valid"] or authority != AI_FINAL_AUTHORITY:
                raise ProductClosureExecutionError(
                    f"AI-final validation failed for {document_id}: {validation}"
                )
            with Session(engine) as session:
                release = LiteratureReleaseService(
                    settings, session, vector_store
                ).publish(
                    document_id=document_id,
                    reviewed_package_path=reviewed_package,
                    review_revision_id=revision_id,
                    reviewer="owner-delegated-deepseek-ai-final",
                    confirm_release=True,
                    review_authority=authority,
                )
            actual_usage = {
                "billable_calls": int(review.provider_calls),
                "input_tokens": int(review.input_tokens),
                "output_tokens": int(review.output_tokens),
            }
            for key in completed_usage:
                completed_usage[key] += actual_usage[key]
            document_results.append(
                {
                    "document_id": document_id,
                    "status": "released_and_indexed",
                    "review": review.model_dump(mode="json"),
                    "review_artifact_validation": validation,
                    "release": release.model_dump(mode="json"),
                    "actual_usage": actual_usage,
                    "frozen_input_hashes": check["hashes"],
                }
            )
        except ProductClosureExecutionError:
            raise
        except Exception as exc:
            # Independent-document continuation: retain all raw/checkpoint data
            # and continue reviewing other frozen documents.
            for key in completed_usage:
                completed_usage[key] += latest[key]
            document_results.append(
                {
                    "document_id": document_id,
                    "status": "isolated_failure",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "actual_usage": dict(latest),
                    "frozen_input_hashes": check["hashes"],
                }
            )
        _atomic_json(
            execution_root / "document_results.json",
            {"documents": document_results},
        )

    if any(
        completed_usage[key] > aggregate_limits[f"max_{key}"]
        for key in completed_usage
    ):
        raise ProductClosureExecutionError("aggregate approved budget exceeded")
    completed = sum(
        item["status"] == "released_and_indexed" for item in document_results
    )
    report = {
        "version": "product-closure-ai-final-execution-report-v1",
        "status": "complete" if completed == len(EXPECTED_DOCUMENT_IDS) else "incomplete",
        "plan_sha256": APPROVED_PLAN_SHA256,
        "document_count": len(EXPECTED_DOCUMENT_IDS),
        "released_and_indexed": completed,
        "isolated_failures": len(EXPECTED_DOCUMENT_IDS) - completed,
        "usage": completed_usage,
        "budget": aggregate_limits,
        "provider": "DeepSeek",
        "review_authority": AI_FINAL_AUTHORITY,
        "raw_capture_required": True,
        "reasoning_content_used_as_answer": False,
        "mock_calls": 0,
        "fallback_calls": 0,
        "ocr_calls": 0,
        "generated_at": datetime.now(UTC).isoformat(),
        "documents": document_results,
    }
    _atomic_json(execution_root / "execution_report.json", report)
    manifest_files = {
        path.relative_to(execution_root).as_posix(): _sha(path)
        for path in sorted(execution_root.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    _atomic_json(
        execution_root / "artifact_manifest.json",
        {
            "version": "product-closure-ai-final-execution-manifest-v1",
            "status": report["status"],
            "plan_sha256": APPROVED_PLAN_SHA256,
            "files": manifest_files,
        },
    )
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return report


def resume() -> dict[str, Any]:
    """Prove that the completed graph resumes without provider or DB writes."""

    base_settings = Settings()
    settings = base_settings.model_copy(
        update={
            "aquapu_allow_real_api": True,
            "llm_provider": "deepseek",
            "embedding_provider": "local",
            "deepseek_allow_model_fallback": False,
        }
    )
    plan_path = PROJECT_ROOT / PLAN_RELATIVE_PATH
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    checks = _preflight(settings=settings, plan_path=plan_path, plan=plan)
    execution_root = plan_path.parent / f"ai_final_execution_{APPROVED_PLAN_SHA256[:16]}"
    report_path = execution_root / "execution_report.json"
    if not report_path.is_file():
        raise ProductClosureExecutionError("execution report is missing")
    execution_report_sha = _sha(report_path)
    engine = create_db_engine(settings.database_url)
    init_db(engine)
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir, LocalEmbeddingClient()
    )
    results: list[dict[str, Any]] = []
    for frozen, check in zip(plan["documents"], checks, strict=True):
        document_id = str(frozen["document_id"])
        budget = DOCUMENT_BUDGETS[document_id]
        runtime_root = execution_root / "runtime" / document_id
        document_settings = settings.model_copy(
            update={
                "deepseek_routing_cache_dir": runtime_root / "cache",
                "deepseek_routing_usage_path": runtime_root / "routing_usage.csv",
                "deepseek_routing_report_json_path": runtime_root / "routing_report.json",
                "deepseek_routing_report_markdown_path": runtime_root / "routing_report.md",
            }
        )
        service = LiteratureAIFinalReviewService(document_settings)
        package_before, revision_before, authority_before = (
            service.active_reviewed_package(document_id)
        )
        artifact_hashes_before = {
            path.relative_to(package_before.parent).as_posix(): _sha(path)
            for path in sorted(package_before.parent.rglob("*"))
            if path.is_file()
        }
        response = service.execute(
            job=SimpleNamespace(
                document_id=document_id,
                native_text=True,
                ocr_blocking_page_count=0,
                source_path=check["source_path"],
            ),
            request=LiteratureAIFinalReviewRequest(
                confirm_ai_final_review=True,
                minimum_confidence=float(plan.get("minimum_confidence") or 0.8),
                budget=LiteratureJobBudget(**asdict(budget)),
            ),
            initial_usage={},
            budget_is_cumulative=False,
        )
        package_after, revision_after, authority_after = (
            service.active_reviewed_package(document_id)
        )
        artifact_hashes_after = {
            path.relative_to(package_after.parent).as_posix(): _sha(path)
            for path in sorted(package_after.parent.rglob("*"))
            if path.is_file()
        }
        if (
            not response.review_status.endswith("_idempotent_reuse")
            or revision_before != revision_after
            or authority_before != authority_after
            or artifact_hashes_before != artifact_hashes_after
        ):
            raise ProductClosureExecutionError(
                f"non-idempotent AI-final resume for {document_id}"
            )
        with Session(engine) as session:
            release = LiteratureReleaseService(settings, session, vector_store).publish(
                document_id=document_id,
                reviewed_package_path=package_after,
                review_revision_id=revision_after,
                reviewer="owner-delegated-deepseek-ai-final",
                confirm_release=True,
                review_authority=authority_after,
            )
        if not release.idempotent_reuse or release.database_writes != 0:
            raise ProductClosureExecutionError(
                f"non-idempotent release resume for {document_id}"
            )
        results.append(
            {
                "document_id": document_id,
                "review_resumed": True,
                "review_new_provider_calls": 0,
                "release_idempotent_reuse": True,
                "release_database_writes": 0,
                "revision_id": revision_after,
                "reviewed_package_sha256": _sha(package_after),
                "artifact_hashes_unchanged": True,
            }
        )
    proof = {
        "version": "product-closure-ai-final-resume-proof-v1",
        "resumed": True,
        "plan_sha256": APPROVED_PLAN_SHA256,
        "new_provider_calls": 0,
        "new_input_tokens": 0,
        "new_output_tokens": 0,
        "new_database_writes": 0,
        "execution_report_sha256": execution_report_sha,
        "document_artifact_hashes_unchanged": True,
        "documents": results,
    }
    _atomic_json(execution_root / "execution_resume_proof.json", proof)
    manifest_files = {
        path.relative_to(execution_root).as_posix(): _sha(path)
        for path in sorted(execution_root.rglob("*"))
        if path.is_file() and path.name != "artifact_manifest.json"
    }
    _atomic_json(
        execution_root / "artifact_manifest.json",
        {
            "version": "product-closure-ai-final-execution-manifest-v1",
            "status": "complete",
            "plan_sha256": APPROVED_PLAN_SHA256,
            "files": manifest_files,
        },
    )
    print(json.dumps(proof, ensure_ascii=False, sort_keys=True))
    return proof


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    resume() if arguments.resume else execute()
