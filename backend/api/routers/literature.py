"""Production literature upload, execution, catalog, and fact-search API."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import Annotated

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse
from sqlmodel import Session

from backend.api.dependencies import ensure_writes_allowed, get_vector_store
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.documents import DocumentMetadata
from backend.domain.formal_literature import (
    FormalSampleDetail,
    FormalSampleListResponse,
)
from backend.domain.literature_jobs import (
    LiteratureAIFinalReviewRequest,
    LiteratureAIFinalReviewResponse,
    LiteratureBatchCreateRequest,
    LiteratureBatchListResponse,
    LiteratureBatchRecord,
    LiteratureBudgetAssessmentRequest,
    LiteratureCatalogResponse,
    LiteratureFactSearchResponse,
    LiteratureHybridSearchResponse,
    LiteratureJobBudgetEstimate,
    LiteratureJobDeleteResponse,
    LiteratureJobListResponse,
    LiteratureJobRecord,
    LiteratureJobStartRequest,
    LiteratureJobStatus,
    LiteratureReleaseListResponse,
    LiteratureReleaseRequest,
    LiteratureReleaseResponse,
    LiteratureReviewImportResponse,
    LiteratureReviewPreflightResponse,
    LiteratureTargetStage,
)
from backend.domain.literature_v2 import DocumentLanguage, DocumentType
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.literature_release_repository import (
    LiteratureReleaseRepository,
)
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.formal_literature_explorer import (
    FormalLiteratureExplorerService,
)
from backend.services.literature.ai_final_review import (
    LiteratureAIFinalReviewError,
    LiteratureAIFinalReviewService,
)
from backend.services.literature.catalog import LiteratureCatalogService
from backend.services.literature.job_deletion import LiteratureJobDeletionService
from backend.services.literature.production_batches import LiteratureProductionBatchService
from backend.services.literature.production_jobs import (
    LiteratureJobError,
    LiteratureProductionJobService,
)
from backend.services.literature.release import (
    LiteratureReleaseError,
    LiteratureReleaseService,
)
from backend.services.literature.review_roundtrip import (
    LiteratureReviewRoundtripError,
    LiteratureReviewRoundtripService,
)
from backend.services.vector_store import ChromaVectorStore

router = APIRouter(prefix="/literature", tags=["literature"])
logger = logging.getLogger(__name__)

SessionDependency = Annotated[Session, Depends(get_session)]
VectorStoreDependency = Annotated[ChromaVectorStore, Depends(get_vector_store)]
WritePermission = Annotated[None, Depends(ensure_writes_allowed)]


@router.post(
    "/jobs",
    response_model=LiteratureJobRecord,
    status_code=status.HTTP_201_CREATED,
)
async def create_literature_job(
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    _write_permission: WritePermission,
    file: Annotated[UploadFile, File(description="PDF, DOCX, TXT, or Markdown")],
    title: Annotated[str, Form(min_length=1, max_length=500)],
    document_type: Annotated[str, Form()],
    language: Annotated[str, Form()] = "unknown",
    rights_confirmed: Annotated[bool, Form()] = False,
    index_for_rag: Annotated[bool, Form()] = True,
) -> LiteratureJobRecord:
    """Register and parse one source without making a provider call."""

    try:
        parsed_type = DocumentType(document_type)
        parsed_language = DocumentLanguage(language)
        content = await file.read()
        service = LiteratureProductionJobService(get_settings())
        record = service.create(
            content=content,
            filename=file.filename or "upload",
            title=title,
            document_type=parsed_type,
            language=parsed_language,
            rights_confirmed=rights_confirmed,
        )
    except (LiteratureJobError, ValueError) as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except OSError as exc:
        logger.exception("Literature source persistence failed before preflight completed")
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail=(
                "The backend cannot write the literature upload or job-artifact directories. "
                "Check the ownership and permissions of the mounted data directory."
            ),
        ) from exc

    registration_disposition = record.registration_disposition
    if (
        index_for_rag
        and record.native_text
        and (registration_disposition == "new" or not record.rag_indexed)
    ):
        try:
            ingest_knowledge_document(
                content=content,
                filename=record.original_file_name,
                metadata=DocumentMetadata(
                    title=record.title,
                    # A content-addressed duplicate can be re-uploaded with an
                    # incorrect form selection.  The authoritative job owns the
                    # frozen document classification, so optional RAG recovery
                    # must not relabel the same immutable bytes.
                    document_type=record.document_type.value,
                    collection_name="literature_chunks_real",
                    corpus_source="real",
                ),
                repository=DocumentRepository(session),
                vector_store=vector_store,
                settings=get_settings(),
                document_id_override=record.document_id,
            )
            record = service.store.update(record.job_id, rag_indexed=True)
        except Exception as exc:  # noqa: BLE001 - isolate optional RAG persistence failures
            logger.exception(
                "RAG indexing was deferred for literature job %s after successful preflight",
                record.job_id,
            )
            warning = (
                "RAG indexing was deferred because the vector or metadata persistence layer "
                f"rejected the write ({type(exc).__name__}). "
                "The native-text preflight remains valid."
            )
            record = service.store.update(
                record.job_id,
                rag_indexed=False,
                warnings=[*record.warnings, warning],
            )
    if registration_disposition == "reused_existing_source":
        record = record.model_copy(update={"registration_disposition": registration_disposition})
        record = _continue_reused_job_if_interrupted(record)
    return record


@router.get("/jobs", response_model=LiteratureJobListResponse)
def list_literature_jobs() -> LiteratureJobListResponse:
    return LiteratureProductionJobService(get_settings()).list_with_live_progress()


@router.post(
    "/batches",
    response_model=LiteratureBatchRecord,
    status_code=status.HTTP_201_CREATED,
)
def create_literature_batch(
    request: LiteratureBatchCreateRequest,
    _write_permission: WritePermission,
) -> LiteratureBatchRecord:
    """Freeze a multi-document execution contract without calling a provider."""

    try:
        return LiteratureProductionBatchService(get_settings()).create(request)
    except LiteratureJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/batches", response_model=LiteratureBatchListResponse)
def list_literature_batches() -> LiteratureBatchListResponse:
    return LiteratureProductionBatchService(get_settings()).store.list()


@router.get("/batches/{batch_id}", response_model=LiteratureBatchRecord)
def get_literature_batch(batch_id: str) -> LiteratureBatchRecord:
    try:
        return LiteratureProductionBatchService(get_settings()).store.read(batch_id)
    except (KeyError, LiteratureJobError) as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found",
        ) from exc


@router.post("/batches/{batch_id}/start", response_model=LiteratureBatchRecord)
def start_literature_batch(
    batch_id: str,
    _write_permission: WritePermission,
) -> LiteratureBatchRecord:
    """Queue a frozen batch; documents execute sequentially and fail independently."""

    service = LiteratureProductionBatchService(get_settings())
    try:
        queued = service.queue(batch_id)
        _dispatch_batch(batch_id)
        return queued
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found",
        ) from exc
    except LiteratureJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/jobs/{job_id}", response_model=LiteratureJobRecord)
def get_literature_job(job_id: str) -> LiteratureJobRecord:
    try:
        return LiteratureProductionJobService(get_settings()).read_with_live_progress(job_id)
    except (KeyError, LiteratureJobError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc


@router.delete("/jobs/{job_id}", response_model=LiteratureJobDeleteResponse)
def delete_literature_job(
    job_id: str,
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    _write_permission: WritePermission,
) -> LiteratureJobDeleteResponse:
    """Fully delete one inactive source so identical bytes can start a fresh job."""

    try:
        return LiteratureJobDeletionService(
            get_settings(),
            session=session,
            vector_store=vector_store,
        ).delete(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except LiteratureJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except OSError as exc:
        logger.exception("Literature job %s could not be fully deleted", job_id)
        raise HTTPException(
            status_code=status.HTTP_507_INSUFFICIENT_STORAGE,
            detail="The backend could not persist the job deletion.",
        ) from exc


@router.get(
    "/jobs/{job_id}/budget-estimate",
    response_model=LiteratureJobBudgetEstimate,
)
def get_literature_job_budget_estimate(
    job_id: str,
    target_stage: Annotated[LiteratureTargetStage, Query()],
) -> LiteratureJobBudgetEstimate:
    """Return a cumulative budget ceiling sized to the remaining task graph."""

    try:
        return LiteratureProductionJobService(get_settings()).estimate_budget(
            job_id,
            target_stage=target_stage,
        )
    except (KeyError, LiteratureJobError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc


@router.post(
    "/jobs/{job_id}/budget-estimate",
    response_model=LiteratureJobBudgetEstimate,
)
def assess_literature_job_budget(
    job_id: str,
    request: LiteratureBudgetAssessmentRequest,
    _write_permission: WritePermission,
) -> LiteratureJobBudgetEstimate:
    """Make an explicitly confirmed, cached DeepSeek assessment of article samples."""

    if not request.confirm_real_api:
        raise HTTPException(status_code=422, detail="Confirm billed DeepSeek budget assessment")
    try:
        return LiteratureProductionJobService(get_settings()).assess_budget_with_deepseek(
            job_id, target_stage=request.target_stage
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except LiteratureJobError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.post("/jobs/{job_id}/start", response_model=LiteratureJobRecord)
def start_literature_job(
    job_id: str,
    request: LiteratureJobStartRequest,
    _write_permission: WritePermission,
) -> LiteratureJobRecord:
    """Queue an explicit mock or budgeted DeepSeek execution."""

    service = LiteratureProductionJobService(get_settings())
    try:
        queued = service.start(job_id, request)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except LiteratureJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    _dispatch_job(job_id)
    return queued


@router.post("/jobs/{job_id}/resume", response_model=LiteratureJobRecord)
def resume_literature_job(
    job_id: str,
    request: LiteratureJobStartRequest,
    _write_permission: WritePermission,
) -> LiteratureJobRecord:
    """Resume checkpointed work after an interrupted API process."""

    with _THREAD_LOCK:
        active = _ACTIVE_THREADS.get(job_id)
        if active is not None and active.is_alive():
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Job is already executing",
            )
    service = LiteratureProductionJobService(get_settings())
    try:
        queued = service.recover_interrupted(job_id, request)
        _dispatch_job(job_id)
        return queued
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except LiteratureJobError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/jobs/{job_id}/workbook")
def download_literature_workbook(job_id: str) -> FileResponse:
    try:
        record = LiteratureProductionJobService(get_settings()).store.read(job_id)
    except (KeyError, LiteratureJobError) as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    workbook = record.artifacts.get("review_workbook")
    if not workbook or not Path(workbook).is_file():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Workbook not available")
    return FileResponse(
        workbook,
        filename=f"{record.document_id}_review.xlsx",
        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@router.get("/catalog", response_model=LiteratureCatalogResponse)
def list_literature_catalog() -> LiteratureCatalogResponse:
    return LiteratureCatalogService(get_settings()).list_documents()


@router.get("/catalog/{document_id}")
def get_literature_catalog_document(document_id: str) -> dict[str, object]:
    try:
        return LiteratureCatalogService(get_settings()).get_document(document_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Active Stage 3C package not found",
        ) from exc


@router.get("/facts", response_model=LiteratureFactSearchResponse)
def search_literature_facts(
    entity_type: str | None = None,
    document_id: str | None = None,
    query: str | None = None,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> LiteratureFactSearchResponse:
    try:
        return LiteratureCatalogService(get_settings()).search_facts(
            entity_type=entity_type,
            document_id=document_id,
            query=query,
            offset=offset,
            limit=limit,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@router.get("/analytics")
def get_literature_analytics() -> dict[str, object]:
    return LiteratureCatalogService(get_settings()).analytics()


@router.post(
    "/jobs/{job_id}/review/preflight",
    response_model=LiteratureReviewPreflightResponse,
)
async def preflight_literature_review(
    job_id: str,
    _write_permission: WritePermission,
    file: Annotated[UploadFile, File(description="Completed Stage 4A workbook")],
) -> LiteratureReviewPreflightResponse:
    try:
        record = LiteratureProductionJobService(get_settings()).store.read(job_id)
        return LiteratureReviewRoundtripService(get_settings()).preflight(
            document_id=record.document_id,
            workbook_content=await file.read(),
            filename=file.filename or "review.xlsx",
        )
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except LiteratureReviewRoundtripError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/{job_id}/review/import",
    response_model=LiteratureReviewImportResponse,
)
async def import_literature_review(
    job_id: str,
    _write_permission: WritePermission,
    file: Annotated[UploadFile, File(description="Preflight-valid Stage 4A workbook")],
) -> LiteratureReviewImportResponse:
    try:
        record = LiteratureProductionJobService(get_settings()).store.read(job_id)
        result = LiteratureReviewRoundtripService(get_settings()).import_review(
            document_id=record.document_id,
            workbook_content=await file.read(),
            filename=file.filename or "review.xlsx",
        )
        LiteratureProductionJobService(get_settings()).store.update(
            job_id,
            artifacts={**record.artifacts, "stage4b": result.artifact_dir},
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except LiteratureReviewRoundtripError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/{job_id}/review/ai-final",
    response_model=LiteratureAIFinalReviewResponse,
)
def run_literature_ai_final_review(
    job_id: str,
    request: LiteratureAIFinalReviewRequest,
    _write_permission: WritePermission,
) -> LiteratureAIFinalReviewResponse:
    """Delegate final source-bound review to AI without claiming human approval."""

    try:
        jobs = LiteratureProductionJobService(get_settings())
        record = jobs.store.read(job_id)

        def persist_usage(usage: dict[str, int]) -> None:
            # Standalone AI review budgets are additional to the extraction
            # ledger. The review checkpoint itself restores any interrupted
            # AI-review attempts and its frozen upstream ledger baseline.
            jobs.store.update(job_id, usage=usage)

        job_root = get_settings().literature_job_root / job_id
        review_settings = get_settings().model_copy(
            update={
                "deepseek_routing_cache_dir": job_root / "cache",
                "deepseek_routing_usage_path": job_root / "routing_usage.csv",
            }
        )
        result = LiteratureAIFinalReviewService(review_settings).execute(
            job=record,
            request=request,
            on_usage=persist_usage,
            initial_usage=record.usage,
        )
        current = jobs.store.read(job_id)
        jobs.store.update(
            job_id,
            artifacts={**current.artifacts, "stage4b": result.artifact_dir},
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except (LiteratureAIFinalReviewError, LiteratureJobError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.post(
    "/jobs/{job_id}/release",
    response_model=LiteratureReleaseResponse,
)
def release_literature_job(
    job_id: str,
    request: LiteratureReleaseRequest,
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    _write_permission: WritePermission,
) -> LiteratureReleaseResponse:
    try:
        record = LiteratureProductionJobService(get_settings()).store.read(job_id)
        package_path, revision_id, review_authority = LiteratureAIFinalReviewService(
            get_settings()
        ).active_reviewed_package(record.document_id)
        result = LiteratureReleaseService(get_settings(), session, vector_store).publish(
            document_id=record.document_id,
            reviewed_package_path=package_path,
            review_revision_id=revision_id,
            reviewer=request.reviewer,
            confirm_release=request.confirm_release,
            review_authority=review_authority,
        )
        LiteratureProductionJobService(get_settings()).store.update(
            job_id,
            artifacts={
                **record.artifacts,
                "release_id": result.release_id,
                "release_manifest": (
                    get_settings().literature_release_root
                    / record.document_id
                    / result.release_id
                    / "release_manifest.json"
                ).as_posix(),
            },
        )
        return result
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found") from exc
    except (LiteratureReviewRoundtripError, LiteratureReleaseError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc


@router.get("/releases", response_model=LiteratureReleaseListResponse)
def list_literature_releases(
    session: SessionDependency,
    vector_store: VectorStoreDependency,
) -> LiteratureReleaseListResponse:
    return LiteratureReleaseService(get_settings(), session, vector_store).list_releases()


@router.get("/releases/analytics")
def literature_release_analytics(
    session: SessionDependency,
    vector_store: VectorStoreDependency,
) -> dict[str, object]:
    return LiteratureReleaseService(get_settings(), session, vector_store).analytics()


@router.get("/formal-samples", response_model=FormalSampleListResponse)
def list_formal_literature_samples(
    session: SessionDependency,
    offset: Annotated[int, Query(ge=0)] = 0,
    limit: Annotated[int, Query(ge=1, le=500)] = 200,
    document_id: str | None = None,
    query: str | None = None,
    availability: str | None = None,
    missing_status: str | None = None,
) -> FormalSampleListResponse:
    """List Samples and explicitly linked entities from active formal releases."""

    return FormalLiteratureExplorerService(LiteratureReleaseRepository(session)).list_samples(
        offset=offset,
        limit=limit,
        document_id=document_id,
        query=query,
        availability=availability,
        missing_status=missing_status,
    )


@router.get("/formal-samples/{sample_id}", response_model=FormalSampleDetail)
def get_formal_literature_sample(
    sample_id: str,
    session: SessionDependency,
    document_id: Annotated[str, Query(min_length=1)],
) -> FormalSampleDetail:
    """Return one Sample with only its explicit formal entity relationships."""

    detail = FormalLiteratureExplorerService(LiteratureReleaseRepository(session)).sample_detail(
        document_id=document_id, sample_id=sample_id
    )
    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Formal sample was not found in the active release plane",
        )
    return detail


@router.get("/search", response_model=LiteratureHybridSearchResponse)
def hybrid_literature_search(
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    query: str = "",
    document_id: str | None = None,
    entity_type: str | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
) -> LiteratureHybridSearchResponse:
    return LiteratureReleaseService(get_settings(), session, vector_store).hybrid_search(
        query=query,
        document_id=document_id,
        entity_type=entity_type,
        limit=limit,
    )


def _run_job(job_id: str) -> None:
    try:
        LiteratureProductionJobService(get_settings()).run(job_id)
    finally:
        with _THREAD_LOCK:
            _ACTIVE_THREADS.pop(job_id, None)


_THREAD_LOCK = threading.Lock()
_ACTIVE_THREADS: dict[str, threading.Thread] = {}
_ACTIVE_BATCH_THREADS: dict[str, threading.Thread] = {}


def _continue_reused_job_if_interrupted(
    record: LiteratureJobRecord,
) -> LiteratureJobRecord:
    """Attach to a live duplicate upload or resume its interrupted worker."""

    if record.status not in {
        LiteratureJobStatus.QUEUED,
        LiteratureJobStatus.RUNNING,
    }:
        return record
    with _THREAD_LOCK:
        active = _ACTIVE_THREADS.get(record.job_id)
        if active is not None and active.is_alive():
            return record
    if record.execution_mode is None or record.target_stage is None:
        return record
    request = LiteratureJobStartRequest(
        mode=record.execution_mode,
        target_stage=record.target_stage,
        budget=record.budget,
        enforce_cumulative_budget=record.enforce_cumulative_budget,
        routing_profile=record.routing_profile,
        confirm_real_api=record.execution_mode.value == "deepseek",
        confirm_ai_final_review=record.ai_final_review_delegated,
        ai_final_minimum_confidence=record.ai_final_minimum_confidence,
    )
    service = LiteratureProductionJobService(get_settings())
    try:
        queued = service.recover_interrupted(record.job_id, request)
    except LiteratureJobError:
        # A live lock owned by another worker/process is authoritative. Reattach
        # to the persisted record instead of risking duplicate provider calls.
        return service.store.read(record.job_id).model_copy(
            update={"registration_disposition": "reused_existing_source"}
        )
    _dispatch_job(record.job_id)
    return queued.model_copy(update={"registration_disposition": "resumed_existing_source"})


def _dispatch_job(job_id: str) -> None:
    """Return the HTTP response immediately while a single job worker runs."""

    with _THREAD_LOCK:
        active = _ACTIVE_THREADS.get(job_id)
        if active is not None and active.is_alive():
            raise LiteratureJobError("Job is already executing")
        worker = threading.Thread(
            target=_run_job,
            args=(job_id,),
            name=f"literature-{job_id}",
            daemon=True,
        )
        _ACTIVE_THREADS[job_id] = worker
        worker.start()


def _run_batch(batch_id: str) -> None:
    try:
        LiteratureProductionBatchService(get_settings()).run(batch_id)
    finally:
        with _THREAD_LOCK:
            _ACTIVE_BATCH_THREADS.pop(batch_id, None)


def _dispatch_batch(batch_id: str) -> None:
    with _THREAD_LOCK:
        active = _ACTIVE_BATCH_THREADS.get(batch_id)
        if active is not None and active.is_alive():
            raise LiteratureJobError("Batch is already executing")
        worker = threading.Thread(
            target=_run_batch,
            args=(batch_id,),
            name=f"literature-{batch_id}",
            daemon=True,
        )
        _ACTIVE_BATCH_THREADS[batch_id] = worker
        worker.start()
