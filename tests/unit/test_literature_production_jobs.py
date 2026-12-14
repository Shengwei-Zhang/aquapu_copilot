"""Production literature job and structured-catalog tests."""

import hashlib
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureBatchCreateRequest,
    LiteratureBatchStatus,
    LiteratureJobRecord,
    LiteratureJobStartRequest,
    LiteratureJobStatus,
    LiteratureStageState,
    LiteratureTargetStage,
)
from backend.domain.literature_v2 import DocumentLanguage, DocumentType
from backend.domain.models import (
    KnowledgeDocument,
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureRelease,
)
from backend.llm.routing.models import RiskLevel, TaskComplexity, TaskContext, ThinkingMode
from backend.llm.routing.task_types import TaskType
from backend.services.literature.catalog import LiteratureCatalogService
from backend.services.literature.job_deletion import LiteratureJobDeletionService
from backend.services.literature.production_batches import LiteratureProductionBatchService
from backend.services.literature.production_jobs import (
    LiteratureJobError,
    LiteratureJobStore,
    LiteratureProductionJobService,
    _classify_native_text_page_exceptions,
    _ProductionProfileRouter,
)


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        _env_file=None,
        literature_v2_corpus_root=tmp_path / "corpus",
        literature_v2_parsed_root=tmp_path / "parsed",
        literature_v2_stage2_root=tmp_path / "stage2",
        literature_v2_stage3a_root=tmp_path / "stage3a",
        literature_v2_stage3b_root=tmp_path / "stage3b",
        literature_v2_stage3c_root=tmp_path / "stage3c",
        literature_v2_stage4a_root=tmp_path / "stage4a",
        literature_v2_stage4a2_root=tmp_path / "stage4a2",
        literature_v2_stage4b_root=tmp_path / "stage4b",
        literature_release_root=tmp_path / "releases",
        literature_job_root=tmp_path / "jobs",
        literature_upload_root=tmp_path / "corpus" / "uploads",
        literature_v2_reports_root=tmp_path / "reports",
        literature_v2_dry_run_reports_root=tmp_path / "dry-run",
        deepseek_routing_cache_dir=tmp_path / "cache",
        deepseek_routing_usage_path=tmp_path / "routing.csv",
    )


def test_job_store_persists_project_relative_paths_and_restores_runtime_paths(
    tmp_path: Path,
) -> None:
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_job_root=Path("data/jobs"),
    )
    source = tmp_path / "data/uploads/DOC/source.pdf"
    manifest = tmp_path / "data/jobs/JOB-AAAAAAAAAAAAAAAAAAAA/source_manifest.csv"
    artifact = tmp_path / "data/stage2/real/DOC"
    source.parent.mkdir(parents=True)
    manifest.parent.mkdir(parents=True)
    artifact.mkdir(parents=True)
    source.write_bytes(b"portable source")
    manifest.write_text("document_id\nDOC\n", encoding="utf-8")
    record = LiteratureJobRecord(
        job_id="JOB-AAAAAAAAAAAAAAAAAAAA",
        document_id="DOC",
        title="Portable task",
        original_file_name="source.pdf",
        source_path=source.as_posix(),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        manifest_path=manifest.as_posix(),
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        status=LiteratureJobStatus.READY,
        artifacts={"stage2": artifact.as_posix()},
        stage_states=[
            LiteratureStageState(
                stage=LiteratureTargetStage.STAGE2,
                artifact_dir=artifact.as_posix(),
            )
        ],
    )
    store = LiteratureJobStore(settings)

    store.write(record)

    persisted = json.loads(store.path(record.job_id).read_text(encoding="utf-8"))
    assert persisted["source_path"] == "data/uploads/DOC/source.pdf"
    assert persisted["manifest_path"] == ("data/jobs/JOB-AAAAAAAAAAAAAAAAAAAA/source_manifest.csv")
    assert persisted["artifacts"]["stage2"] == "data/stage2/real/DOC"
    restored = store.read(record.job_id)
    assert restored.source_path == source.as_posix()
    assert restored.manifest_path == manifest.as_posix()
    assert restored.artifacts["stage2"] == artifact.as_posix()
    assert restored.stage_states[0].artifact_dir == artifact.as_posix()


def test_production_job_runs_existing_pipeline_to_review_workbook(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    content = (
        "Waterborne polyurethane synthesis and performance. "
        "Sample A was prepared by charging polyol and diisocyanate. "
        "Peel strength was tested according to ASTM. " * 100
    ).encode()

    created = service.create(
        content=content,
        filename="article.txt",
        title="Production article",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage4a"),
    )
    completed = service.run(queued.job_id)

    assert created.status == "ready"
    assert completed.status in {"completed", "completed_with_issues"}
    assert [stage.status for stage in completed.stage_states] == [
        "completed",
        "completed",
        "completed",
        "completed",
        "completed",
        "not_started",
    ]
    assert Path(completed.artifacts["review_workbook"]).is_file()
    assert completed.usage.get("billable_calls", 0) == 0
    assert service.store.read(created.job_id).source_sha256 == created.source_sha256


def test_duplicate_upload_reuses_existing_job_and_checkpoint(tmp_path: Path) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same immutable source with sample and method evidence. " * 80).encode()
    created = service.create(
        content=content,
        filename="first-name.txt",
        title="Original title",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )
    service.store.update(
        queued.job_id,
        usage={"billable_calls": 2, "input_tokens": 500, "output_tokens": 60},
    )

    duplicate = service.create(
        content=content,
        filename="renamed.txt",
        title="Renamed title",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == created.job_id
    assert duplicate.status == "queued"
    assert duplicate.registration_disposition == "reused_existing_source"
    assert duplicate.usage["billable_calls"] == 2
    assert service.store.list().total == 1


def test_delete_job_clears_local_state_and_same_source_creates_fresh_job(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Document source evidence. " * 80).encode(),
        filename="delete-me.txt",
        title="Delete inactive task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    artifact_dir = settings.literature_v2_stage2_root / "real" / created.document_id
    artifact_dir.mkdir(parents=True)
    artifact_path = artifact_dir / "document_profile.json"
    artifact_path.write_text("{}\n", encoding="utf-8")
    batch = LiteratureProductionBatchService(settings).create(
        LiteratureBatchCreateRequest(job_ids=[created.job_id])
    )
    paused = service.store.update(
        created.job_id,
        status=LiteratureJobStatus.PAUSED_FOR_BUDGET,
        rag_indexed=True,
        artifacts={"stage2": artifact_dir.as_posix()},
    )
    job_dir = service.store.path(paused.job_id).parent
    (job_dir / "provider-cache.json").write_text("{}\n", encoding="utf-8")

    result = LiteratureJobDeletionService(settings).delete(paused.job_id)

    assert result.job_id == paused.job_id
    assert result.previous_status == LiteratureJobStatus.PAUSED_FOR_BUDGET
    assert result.deletion_mode == "hard_delete"
    assert result.recoverable is False
    assert result.deleted_job_ids == [paused.job_id]
    assert result.deleted_batch_ids == [batch.batch_id]
    assert result.deleted_document_ids == [paused.document_id]
    assert result.removed_path_count == 5
    assert not job_dir.exists()
    assert not Path(paused.source_path).exists()
    assert not artifact_path.exists()
    assert not LiteratureProductionBatchService(settings).store.path(batch.batch_id).exists()
    assert service.store.list().total == 0
    with pytest.raises(KeyError):
        service.store.read(paused.job_id)

    recreated = service.create(
        content=("Document source evidence. " * 80).encode(),
        filename="delete-me.txt",
        title="Fresh task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    assert recreated.job_id != paused.job_id
    assert recreated.registration_disposition == "new"
    assert recreated.status == LiteratureJobStatus.READY


def test_delete_job_clears_rag_and_formal_release_records(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    jobs = LiteratureProductionJobService(settings)
    created = jobs.create(
        content=("Released document source evidence. " * 80).encode(),
        filename="released.txt",
        title="Released task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    completed = jobs.store.update(
        created.job_id,
        status=LiteratureJobStatus.COMPLETED,
        rag_indexed=True,
    )
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    SQLModel.metadata.create_all(engine)

    class RecordingVectorStore:
        def __init__(self) -> None:
            self.deleted: list[tuple[str, str]] = []

        def delete_document(self, *, collection_name: str, document_id: str) -> None:
            self.deleted.append((collection_name, document_id))

    vectors = RecordingVectorStore()
    release_id = "LREL-DELETE-TEST"
    now = datetime.now(UTC)
    with Session(engine) as session:
        session.add(
            KnowledgeDocument(
                document_id=completed.document_id,
                title=completed.title,
                filename=completed.original_file_name,
                document_type=completed.document_type.value,
                collection_name="literature_chunks_real",
                source_path=completed.source_path,
                content_sha256=completed.source_sha256,
                chunk_count=2,
                ingested_at=now,
            )
        )
        session.add(
            LiteratureRelease(
                release_id=release_id,
                document_id=completed.document_id,
                source_sha256=completed.source_sha256,
                package_sha256="a" * 64,
                review_revision_id="review-delete-test",
                review_artifact_path="review.json",
                reviewer="test",
                status="released",
                entity_count=1,
                evidence_count=1,
                vector_indexed_count=1,
                created_at=now,
                released_at=now,
            )
        )
        session.add(
            LiteratureEntityRecord(
                release_id=release_id,
                document_id=completed.document_id,
                entity_type="sample",
                entity_id="SMP-DELETE-TEST",
                searchable_text="sample",
                payload_json="{}",
            )
        )
        session.add(
            LiteratureEvidenceRecord(
                release_id=release_id,
                document_id=completed.document_id,
                evidence_id="EVID-DELETE-TEST",
                source_quote="source",
                locator_json="{}",
            )
        )
        session.commit()

        result = LiteratureJobDeletionService(
            settings,
            session=session,
            vector_store=vectors,  # type: ignore[arg-type]
        ).delete(completed.job_id)

        assert session.get(KnowledgeDocument, completed.document_id) is None
        assert session.get(LiteratureRelease, release_id) is None
        assert result.database_rows_deleted == {
            "knowledge_documents": 1,
            "literature_entities": 1,
            "literature_evidence": 1,
            "literature_releases": 1,
        }
        assert set(result.vector_collections_cleaned) == {
            "literature_chunks",
            "literature_chunks_real",
            "literature_formal_entities",
        }
        assert (
            "literature_chunks_real",
            completed.document_id,
        ) in vectors.deleted


@pytest.mark.parametrize(
    "active_status",
    [
        LiteratureJobStatus.PREFLIGHTING,
        LiteratureJobStatus.QUEUED,
        LiteratureJobStatus.RUNNING,
    ],
)
def test_delete_job_rejects_active_statuses(
    tmp_path: Path,
    active_status: LiteratureJobStatus,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    created = service.create(
        content=("Active document source evidence. " * 80).encode(),
        filename=f"{active_status.value}.txt",
        title="Active task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    service.store.update(created.job_id, status=active_status)

    with pytest.raises(LiteratureJobError, match="cannot be deleted"):
        LiteratureJobDeletionService(service.settings).delete(created.job_id)

    assert service.store.read(created.job_id).status == active_status


def test_delete_job_rejects_active_batch_reference(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Batched document source evidence. " * 80).encode(),
        filename="batched.txt",
        title="Batched task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    batches = LiteratureProductionBatchService(settings)
    batch = batches.create(LiteratureBatchCreateRequest(job_ids=[created.job_id]))
    batches.store.update(batch.batch_id, status=LiteratureBatchStatus.QUEUED)

    with pytest.raises(LiteratureJobError, match="Active batch"):
        LiteratureJobDeletionService(settings).delete(created.job_id)

    assert service.store.read(created.job_id).status == LiteratureJobStatus.READY
    assert batches.store.read(batch.batch_id).status == LiteratureBatchStatus.QUEUED


def test_duplicate_upload_prefers_running_job_over_newer_empty_queue(tmp_path: Path) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same source with a live provider worker. " * 80).encode()
    running = service.create(
        content=content,
        filename="live.txt",
        title="Live source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    running = service.start(
        running.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )
    running = service.store.update(running.job_id, status=LiteratureJobStatus.RUNNING)
    shadow = running.model_copy(
        update={
            "job_id": "JOB-AAAAAAAAAAAAAAAAAAAA",
            "status": LiteratureJobStatus.QUEUED,
            "created_at": running.created_at + timedelta(seconds=1),
            "updated_at": running.updated_at + timedelta(seconds=1),
            "usage": {},
        }
    )
    service.store.write(shadow)

    duplicate = service.create(
        content=content,
        filename="renamed.txt",
        title="Duplicate upload",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == running.job_id
    assert duplicate.status == LiteratureJobStatus.RUNNING
    assert duplicate.registration_disposition == "reused_existing_source"


def test_duplicate_upload_prefers_completed_result_over_empty_queue(tmp_path: Path) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same source with a completed authoritative result. " * 80).encode()
    completed = service.create(
        content=content,
        filename="complete.txt",
        title="Completed source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    completed = service.store.update(
        completed.job_id,
        status=LiteratureJobStatus.COMPLETED,
    )
    shadow = completed.model_copy(
        update={
            "job_id": "JOB-BBBBBBBBBBBBBBBBBBBB",
            "status": LiteratureJobStatus.QUEUED,
            "created_at": completed.created_at + timedelta(seconds=1),
            "updated_at": completed.updated_at + timedelta(seconds=1),
            "usage": {},
        }
    )
    service.store.write(shadow)

    duplicate = service.create(
        content=content,
        filename="renamed.txt",
        title="Duplicate upload",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == completed.job_id
    assert duplicate.status == LiteratureJobStatus.COMPLETED


def test_duplicate_upload_reuses_deepest_source_across_document_type_ids(
    tmp_path: Path,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same thesis bytes must have one authoritative pipeline. " * 80).encode()
    thesis = service.create(
        content=content,
        filename="thesis.txt",
        title="Frozen thesis",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    completed_states = [
        state.model_copy(
            update={
                "status": "completed",
                "validation_status": "valid",
                "progress_percent": 100.0,
            }
        )
        if state.stage in {LiteratureTargetStage.STAGE2, LiteratureTargetStage.STAGE3A}
        else state
        for state in thesis.stage_states
    ]
    thesis = service.store.update(
        thesis.job_id,
        status=LiteratureJobStatus.COMPLETED_WITH_ISSUES,
        stage_states=completed_states,
        artifacts={"stage2": "/stage2/thesis", "stage3a": "/stage3a/thesis"},
        usage={"billable_calls": 25, "input_tokens": 1000, "output_tokens": 500},
    )

    duplicate = service.create(
        content=content,
        filename="same-source.txt",
        title="Incorrectly classified upload",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == thesis.job_id
    assert duplicate.document_id == thesis.document_id
    assert duplicate.document_type == DocumentType.MASTER_THESIS
    assert duplicate.registration_disposition == "reused_existing_source"
    assert service.store.list().total == 1


def test_duplicate_upload_prefers_deeper_checkpoint_over_live_cross_type_shadow(
    tmp_path: Path,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Immutable bytes with a historical classification mismatch. " * 80).encode()
    thesis = service.create(
        content=content,
        filename="thesis.txt",
        title="Authoritative thesis",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    thesis_states = [
        state.model_copy(update={"status": "completed", "progress_percent": 100.0})
        if state.stage in {LiteratureTargetStage.STAGE2, LiteratureTargetStage.STAGE3A}
        else state
        for state in thesis.stage_states
    ]
    thesis = service.store.update(
        thesis.job_id,
        status=LiteratureJobStatus.COMPLETED_WITH_ISSUES,
        stage_states=thesis_states,
        artifacts={"stage2": "/stage2/thesis", "stage3a": "/stage3a/thesis"},
    )
    journal_id = f"LIT-{hashlib.sha256(content).hexdigest()[:12].upper()}"
    shadow = thesis.model_copy(
        update={
            "job_id": "JOB-DDDDDDDDDDDDDDDDDDDD",
            "document_id": journal_id,
            "document_type": DocumentType.JOURNAL_ARTICLE,
            "status": LiteratureJobStatus.RUNNING,
            "artifacts": {},
            "stage_states": [
                state.model_copy(
                    update={
                        "status": (
                            "running"
                            if state.stage == LiteratureTargetStage.STAGE2
                            else "not_started"
                        ),
                        "progress_percent": (
                            32.0 if state.stage == LiteratureTargetStage.STAGE2 else 0.0
                        ),
                    }
                )
                for state in thesis.stage_states
            ],
        }
    )
    service.store.write(shadow)

    duplicate = service.create(
        content=content,
        filename="same-source.txt",
        title="Same source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == thesis.job_id
    assert duplicate.document_type == DocumentType.MASTER_THESIS


def test_duplicate_upload_prefers_deep_failed_checkpoint_over_newer_shadow(
    tmp_path: Path,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same source with recoverable Stage 3A work. " * 80).encode()
    progressed = service.create(
        content=content,
        filename="progressed.txt",
        title="Progressed source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    progressed_states = [
        state.model_copy(
            update={
                "status": "completed" if state.stage == LiteratureTargetStage.STAGE2 else "failed",
                "progress_percent": 100.0 if state.stage == LiteratureTargetStage.STAGE2 else 61.0,
            }
        )
        if state.stage in {LiteratureTargetStage.STAGE2, LiteratureTargetStage.STAGE3A}
        else state
        for state in progressed.stage_states
    ]
    progressed = service.store.update(
        progressed.job_id,
        status=LiteratureJobStatus.FAILED,
        stage_states=progressed_states,
        usage={"billable_calls": 48, "input_tokens": 1000, "output_tokens": 500},
        artifacts={"stage2": "/stage2"},
    )
    shadow = progressed.model_copy(
        update={
            "job_id": "JOB-CCCCCCCCCCCCCCCCCCCC",
            "created_at": progressed.created_at + timedelta(seconds=1),
            "updated_at": progressed.updated_at + timedelta(seconds=1),
            "usage": {},
            "artifacts": {"stage2": "/stage2"},
            "stage_states": [
                state.model_copy(
                    update={"progress_percent": 0.0}
                    if state.stage == LiteratureTargetStage.STAGE3A
                    else {}
                )
                for state in progressed.stage_states
            ],
        }
    )
    service.store.write(shadow)

    duplicate = service.create(
        content=content,
        filename="same-source.txt",
        title="Same source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    assert duplicate.job_id == progressed.job_id
    assert duplicate.usage["billable_calls"] == 48


def test_task_budget_uses_remaining_checkpoint_units_not_fixed_defaults(
    tmp_path: Path,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    created = service.create(
        content=("Checkpointed extraction task. " * 80).encode(),
        filename="checkpointed.txt",
        title="Checkpointed task",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    states = [
        state.model_copy(
            update={
                "status": "completed",
                "progress_percent": 100.0,
            }
        )
        if state.stage == LiteratureTargetStage.STAGE2
        else state.model_copy(
            update={
                "status": "failed",
                "progress_percent": 61.0,
                "progress_completed": 19,
                "progress_total": 22,
                "progress_unit": "execution units",
            }
        )
        if state.stage == LiteratureTargetStage.STAGE3A
        else state
        for state in created.stage_states
    ]
    service.store.update(
        created.job_id,
        status=LiteratureJobStatus.FAILED,
        stage_states=states,
        usage={"billable_calls": 48, "input_tokens": 292_015, "output_tokens": 476_832},
    )

    estimate = service.estimate_budget(
        created.job_id,
        target_stage=LiteratureTargetStage.STAGE3A,
    )

    assert estimate.remaining_semantic_units == 3
    assert estimate.structured_repair_reserve == 1
    assert estimate.transport_retry_reserve == 2
    assert [item.stage for item in estimate.stage_estimates] == [LiteratureTargetStage.STAGE3A]
    assert estimate.stage_estimates[0].basis == "checkpoint execution-unit progress"
    assert estimate.minimum_cumulative_budget.max_billable_calls == 51
    assert estimate.recommended_cumulative_budget.max_billable_calls == 54
    assert estimate.recommended_cumulative_budget.max_input_tokens > 292_015
    assert estimate.recommended_cumulative_budget.max_output_tokens > 476_832


def test_deepseek_budget_doubles_remaining_only_and_reuses_cached_assessment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"aquapu_allow_real_api": True, "deepseek_api_key": "test-key"}
    )
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Polyurethane tensile strength 42 MPa and elongation 250%. " * 80).encode(),
        filename="article.txt",
        title="Polyurethane article",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    service.store.update(
        created.job_id,
        usage={"billable_calls": 10, "input_tokens": 100_000, "output_tokens": 50_000},
    )
    calls = []

    class FakeDeepSeekClient:
        def __init__(self, *_args: object) -> None:
            self.last_call_metrics = SimpleNamespace(
                retry_count=0, repair_count=0, prompt_tokens=300, completion_tokens=80
            )

        def generate_structured(self, _system: str, prompt: str, _schema: object) -> object:
            calls.append(json.loads(prompt))
            return SimpleNamespace(
                remaining_billable_calls=100,
                remaining_input_tokens=2_000_000,
                remaining_output_tokens=1_000_000,
                information_assessment="Dense measurements and tables",
            )

    monkeypatch.setattr(
        "backend.services.literature.production_jobs.DeepSeekClient", FakeDeepSeekClient
    )
    assessed = service.assess_budget_with_deepseek(
        created.job_id, target_stage=LiteratureTargetStage.STAGE2
    )
    assert len(calls) == 1
    assert "Polyurethane tensile strength" in calls[0]["sample"]
    assert assessed.recommended_cumulative_budget.max_billable_calls == 210
    assert assessed.recommended_cumulative_budget.max_input_tokens == 4_100_000
    assert assessed.recommended_cumulative_budget.max_output_tokens == 2_050_000
    assert assessed.estimation_usage == {
        "minimum_attempted_calls": 1,
        "last_call_input_tokens": 300,
        "last_call_output_tokens": 80,
    }
    cached = service.estimate_budget(created.job_id, target_stage=LiteratureTargetStage.STAGE2)
    assert cached.estimation_source == "deepseek"
    service.assess_budget_with_deepseek(created.job_id, target_stage=LiteratureTargetStage.STAGE2)
    assert len(calls) == 1

    service.store.update(
        created.job_id,
        usage={"billable_calls": 11, "input_tokens": 101_000, "output_tokens": 50_100},
    )
    assert (
        service.estimate_budget(
            created.job_id, target_stage=LiteratureTargetStage.STAGE2
        ).estimation_source
        == "task_graph"
    )


def test_stage2_budget_uses_observed_checkpoint_batch_size(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content="\n\n".join(
            f"Checkpointed thesis paragraph {index} with native text." for index in range(240)
        ).encode(),
        filename="thesis.txt",
        title="Long thesis",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    states = [
        state.model_copy(
            update={
                "status": "budget_blocked",
                "progress_completed": 120,
                "progress_total": 240,
                "progress_unit": "blocks",
            }
        )
        if state.stage == LiteratureTargetStage.STAGE2
        else state
        for state in created.stage_states
    ]
    service.store.update(
        created.job_id,
        status=LiteratureJobStatus.FAILED,
        stage_states=states,
        usage={"billable_calls": 4, "input_tokens": 40_000, "output_tokens": 20_000},
    )
    checkpoint = (
        settings.literature_v2_stage2_root
        / "mock"
        / created.document_id
        / "section_map_batch_progress.json"
    )
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_text(
        json.dumps(
            {
                "completed_batches": {
                    "one": {"block_ids": [f"B-{index}" for index in range(60)]},
                    "two": {"block_ids": [f"C-{index}" for index in range(60)]},
                }
            }
        ),
        encoding="utf-8",
    )

    estimate = service.estimate_budget(
        created.job_id,
        target_stage=LiteratureTargetStage.STAGE2,
    )

    # Two section-map batches remain.  Four conservative chunk-classification
    # batches are also included so a normal Stage 2 run is not stopped after
    # section mapping merely because the downstream graph was not materialized.
    assert estimate.remaining_semantic_units == 6
    assert estimate.stage_estimates[0].basis == (
        "checkpoint section coverage plus complete downstream Stage 2 graph"
    )


def test_duplicate_upload_preserves_original_frozen_metadata(tmp_path: Path) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Same immutable source. " * 80).encode()
    original = service.create(
        content=content,
        filename="source.txt",
        title="Source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    duplicate = service.create(
        content=content,
        filename="source.txt",
        title="Changed title is ignored for an immutable source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.ZH,
        rights_confirmed=True,
    )

    assert duplicate.job_id == original.job_id
    assert duplicate.language == DocumentLanguage.EN
    assert duplicate.title == "Source"


def test_live_progress_recovers_legacy_stage2_block_coverage(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Progress source block. " * 80).encode(),
        filename="progress.txt",
        title="Progress source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )
    service.store.update(
        queued.job_id,
        status=LiteratureJobStatus.RUNNING,
        block_count=10,
    )
    service._mark_stage(  # noqa: SLF001 - exercise persisted compatibility overlay
        queued.job_id,
        LiteratureTargetStage.STAGE2,
        "running",
    )
    progress_path = (
        settings.literature_v2_stage2_root
        / "mock"
        / created.document_id
        / "section_map_batch_progress.json"
    )
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path.write_text(
        json.dumps({"completed_batches": {"batch-1": {"block_ids": ["B1", "B2", "B3", "B4"]}}}),
        encoding="utf-8",
    )

    live = service.read_with_live_progress(queued.job_id)
    stage2 = next(item for item in live.stage_states if item.stage == "stage2")

    assert stage2.progress_percent == pytest.approx(31.2)
    assert stage2.progress_phase == "Section mapping"
    assert stage2.progress_completed == 4
    assert stage2.progress_total == 10
    assert service.store.read(queued.job_id).stage_states[0].progress_percent == 0


def test_failed_stage2_budget_pause_is_exposed_as_resumable(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Long thesis source block. " * 80).encode(),
        filename="thesis.txt",
        title="Long thesis",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )
    service.store.update(
        queued.job_id,
        status=LiteratureJobStatus.FAILED,
        block_count=10,
    )
    service._mark_stage(  # noqa: SLF001 - exercise compatibility overlay
        queued.job_id,
        LiteratureTargetStage.STAGE2,
        "failed",
        validation_status="corrupt",
        error="Missing Stage 2 artifacts",
    )
    stage2_dir = settings.literature_v2_stage2_root / "mock" / created.document_id
    stage2_dir.mkdir(parents=True, exist_ok=True)
    (stage2_dir / "stage2_report.json").write_text(
        json.dumps(
            {
                "status": "failed",
                "errors": [
                    "ProviderBudgetExceeded: remaining output budget cannot preserve "
                    "frozen max_tokens"
                ],
            }
        ),
        encoding="utf-8",
    )
    (stage2_dir / "section_map_batch_progress.json").write_text(
        json.dumps({"completed_batches": {"batch-1": {"block_ids": ["B1", "B2"]}}}),
        encoding="utf-8",
    )

    live = service.read_with_live_progress(queued.job_id)
    stage2 = next(item for item in live.stage_states if item.stage == "stage2")

    assert live.status == LiteratureJobStatus.FAILED
    assert stage2.status == "budget_blocked"
    assert stage2.validation_status == "budget_blocked"
    assert stage2.progress_percent == pytest.approx(21.6)
    assert "ProviderBudgetExceeded" in str(stage2.error)
    assert service.store.read(queued.job_id).stage_states[0].status == "failed"

    listed = service.list_with_live_progress()
    listed_stage2 = next(
        item for item in listed.items if item.job_id == queued.job_id
    ).stage_states[0]
    assert listed_stage2.status == "budget_blocked"


def test_failed_stage2_exposes_primary_report_error_instead_of_missing_artifacts(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Thesis profile source. " * 80).encode(),
        filename="profile.txt",
        title="Profile source",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )
    service.store.update(queued.job_id, status=LiteratureJobStatus.FAILED)
    service._mark_stage(  # noqa: SLF001 - exercise compatibility overlay
        queued.job_id,
        LiteratureTargetStage.STAGE2,
        "failed",
        validation_status="corrupt",
        error="Missing Stage 2 artifacts",
    )
    stage2_dir = settings.literature_v2_stage2_root / "mock" / created.document_id
    stage2_dir.mkdir(parents=True, exist_ok=True)
    primary_error = (
        "ValueError: Profile field ambiguous_section_titles references unknown evidence IDs"
    )
    (stage2_dir / "stage2_report.json").write_text(
        json.dumps({"status": "failed", "errors": [primary_error]}),
        encoding="utf-8",
    )

    live = service.read_with_live_progress(queued.job_id)
    stage2 = next(item for item in live.stage_states if item.stage == "stage2")

    assert stage2.status == "failed"
    assert stage2.validation_status == "failed"
    assert stage2.error == primary_error
    assert stage2.progress_phase == "Stage 2 output validation failed"
    assert live.errors == [primary_error]


def test_interrupted_job_accepts_provably_stale_stage_lock(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Checkpoint recovery source. " * 80).encode(),
        filename="resume.txt",
        title="Resume source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    request = LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a")
    queued = service.start(created.job_id, request)
    service.store.update(queued.job_id, status=LiteratureJobStatus.RUNNING)
    lock = settings.literature_v2_stage2_root / "mock" / created.document_id / "run.lock"
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text(
        json.dumps({"run_id": "interrupted", "pid": os.getpid() + 10_000_000}),
        encoding="utf-8",
    )

    resumed = service.recover_interrupted(created.job_id, request)

    assert resumed.status == "queued"
    assert any("Recovered interrupted API worker" in item for item in resumed.warnings)


def test_stage3a_budget_exhaustion_is_resumable_not_corrupt(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Budget checkpoint source. " * 80).encode(),
        filename="budget.txt",
        title="Budget checkpoint source",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage3a"),
    )

    monkeypatch.setattr(
        "backend.services.literature.production_jobs.Stage2PipelineService.run",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.Stage3APipelineService.run",
        lambda *_args, **_kwargs: None,
    )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.validate_stage2_artifact_set",
        lambda *_args, **_kwargs: {"valid": True, "status": "valid", "issues": []},
    )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.validate_stage3a_artifact_set",
        lambda *_args, **_kwargs: {
            "valid": False,
            "status": "budget_blocked",
            "issues": ["ProviderBudgetExceeded: cumulative limit reached"],
        },
    )

    result = service.run(queued.job_id)
    stage3a = next(item for item in result.stage_states if item.stage == "stage3a")

    assert result.status == "paused_for_budget"
    assert stage3a.status == "budget_blocked"
    assert stage3a.validation_status == "budget_blocked"
    assert stage3a.error == "ProviderBudgetExceeded: cumulative limit reached"
    assert stage3a.progress_phase == "Paused: cumulative budget exhausted"
    assert "artifact validation failed" not in "\n".join(result.errors)
    assert not result.errors


def test_production_job_can_run_through_delegated_ai_final_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"aquapu_allow_real_api": True, "deepseek_api_key": "test-key"}
    )
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Sample A evidence-bound formulation and method. " * 80).encode(),
        filename="ai-final.txt",
        title="AI-final production article",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    workbook = tmp_path / "stage4a" / "review.xlsx"
    workbook.parent.mkdir(parents=True, exist_ok=True)
    workbook.write_bytes(b"workbook")
    ai_dir = tmp_path / "stage4b" / "real" / created.document_id / "revision"
    ai_dir.mkdir(parents=True)

    monkeypatch.setattr(service, "_real_executor", lambda *_: object())
    for pipeline in (
        "Stage2PipelineService",
        "Stage3APipelineService",
        "Stage3BPipelineService",
        "Stage3CPipelineService",
    ):
        monkeypatch.setattr(
            f"backend.services.literature.production_jobs.{pipeline}.run",
            lambda *_args, **_kwargs: None,
        )
    for validator in (
        "validate_stage2_artifact_set",
        "validate_stage3a_artifact_set",
        "validate_stage3b_artifact_set",
        "validate_stage3c_artifact_set",
        "validate_stage4a_artifact_set",
        "validate_ai_final_artifact_set",
    ):
        monkeypatch.setattr(
            f"backend.services.literature.production_jobs.{validator}",
            lambda *_args, **_kwargs: {"valid": True, "status": "valid", "issues": []},
        )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.Stage4APipelineService.export",
        lambda *_args, **_kwargs: SimpleNamespace(workbook_path=workbook.as_posix()),
    )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.Stage4APipelineService.output_dir",
        lambda *_args, **_kwargs: workbook.parent,
    )

    def fake_ai_execute(*_args: object, **kwargs: object) -> SimpleNamespace:
        on_usage = kwargs["on_usage"]
        assert callable(on_usage)
        on_usage(
            {
                "billable_calls": 3,
                "input_tokens": 12_000,
                "output_tokens": 800,
                "semantic_calls": 3,
                "transport_retry_attempts": 0,
            }
        )
        return SimpleNamespace(
            artifact_dir=ai_dir.as_posix(),
            unresolved_count=2,
            review_authority="ai_final_delegated",
        )

    monkeypatch.setattr(
        "backend.services.literature.production_jobs.LiteratureAIFinalReviewService.execute",
        fake_ai_execute,
    )
    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(
            mode="deepseek",
            target_stage="stage4b_ai",
            confirm_real_api=True,
            confirm_ai_final_review=True,
            budget={
                "max_billable_calls": 10,
                "max_input_tokens": 100_000,
                "max_output_tokens": 20_000,
            },
        ),
    )
    completed = service.run(queued.job_id)

    assert [state.status for state in completed.stage_states] == ["completed"] * 6
    assert completed.usage["billable_calls"] == 3
    assert completed.artifacts["ai_final_review_authority"] == "ai_final_delegated"
    assert completed.status == "completed_with_issues"


def test_production_job_resolves_validator_clean_active_revision(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    document_id = "LIT-ACTIVE000001"
    root = settings.literature_v2_stage3c_root / "real" / document_id
    active = root / "revisions" / "r1" / "active_artifacts"
    active.mkdir(parents=True)
    (root / "stage3c_active_revision.json").write_text(
        json.dumps(
            {
                "active_revision": "r1",
                "relative_path": "revisions/r1/active_artifacts",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        "backend.services.literature.production_jobs.validate_stage3c_artifact_set",
        lambda path: {
            "valid": Path(path) == active,
            "status": "valid",
            "issues": [],
        },
    )

    resolved = service._validated_existing_artifact_dir(
        document_id=document_id,
        stage=LiteratureTargetStage.STAGE3C,
        real=True,
    )

    assert resolved == active.resolve()


def test_production_job_rejects_active_revision_pointer_escape(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    service = LiteratureProductionJobService(settings)
    document_id = "LIT-ACTIVE000002"
    root = settings.literature_v2_stage3c_root / "real" / document_id
    root.mkdir(parents=True)
    (root / "stage3c_active_revision.json").write_text(
        json.dumps({"relative_path": "../../outside"}),
        encoding="utf-8",
    )

    with pytest.raises(LiteratureJobError, match="escapes document root"):
        service._validated_existing_artifact_dir(
            document_id=document_id,
            stage=LiteratureTargetStage.STAGE3C,
            real=True,
        )


def test_production_job_requires_source_rights(tmp_path: Path) -> None:
    with pytest.raises(LiteratureJobError, match="rights"):
        LiteratureProductionJobService(_settings(tmp_path)).create(
            content=b"valid native text",
            filename="article.txt",
            title="Article",
            document_type=DocumentType.JOURNAL_ARTICLE,
            language=DocumentLanguage.EN,
            rights_confirmed=False,
        )


def test_legacy_thesis_document_id_must_match_source_hash(tmp_path: Path) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    content = ("Native thesis content. " * 100).encode()
    digest = hashlib.sha256(content).hexdigest()
    created = service.create(
        content=content,
        filename="thesis.txt",
        title="Legacy thesis",
        document_type=DocumentType.MASTER_THESIS,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
        document_id_override=f"LIT-{digest[:12].upper()}",
    )
    assert created.document_id == f"LIT-{digest[:12].upper()}"

    with pytest.raises(LiteratureJobError, match="source SHA"):
        service.create(
            content=content,
            filename="thesis.txt",
            title="Bad legacy thesis",
            document_type=DocumentType.MASTER_THESIS,
            language=DocumentLanguage.EN,
            rights_confirmed=True,
            document_id_override="LIT-AAAAAAAAAAAA",
        )


def test_sparse_nonsemantic_pages_do_not_block_native_document() -> None:
    required = SimpleNamespace(required=True)
    sparse = SimpleNamespace(
        ocr_decision=required,
        quality_issues=[SimpleNamespace(issue_type="too_little_text")],
        cleaned_text="西安工程大学硕士学位论文\n60",
        native_char_count=15,
        source_page_id="PAGE-SPARSE",
        page_index=60,
    )
    toc = SimpleNamespace(
        ocr_decision=required,
        quality_issues=[SimpleNamespace(issue_type="low_language_content")],
        cleaned_text="Table of contents " * 20,
        native_char_count=400,
        source_page_id="PAGE-TOC",
        page_index=2,
    )
    blocking, exceptions = _classify_native_text_page_exceptions(
        SimpleNamespace(pages=[sparse, toc]),
        is_pdf=True,
    )
    assert blocking == 0
    assert [item["disposition"] for item in exceptions] == [
        "excluded_sparse_or_figure_only_page_no_ocr",
        "native_text_quality_false_positive",
    ]


def test_deepseek_start_contract_requires_confirmation_and_budget() -> None:
    with pytest.raises(ValueError, match="confirm_real_api"):
        LiteratureJobStartRequest(
            mode="deepseek",
            target_stage="stage3a",
            confirm_real_api=False,
            budget={
                "max_billable_calls": 10,
                "max_input_tokens": 100_000,
                "max_output_tokens": 20_000,
            },
        )


def test_deepseek_start_can_explicitly_disable_cumulative_budget_enforcement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path).model_copy(
        update={"aquapu_allow_real_api": True, "deepseek_api_key": "test-key"}
    )
    service = LiteratureProductionJobService(settings)
    created = service.create(
        content=("Explicit run without a project cumulative ceiling. " * 80).encode(),
        filename="without-cumulative-ceiling.txt",
        title="Explicit run without a project cumulative ceiling",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    request = LiteratureJobStartRequest(
        mode="deepseek",
        target_stage="stage3a",
        confirm_real_api=True,
        enforce_cumulative_budget=False,
        budget={
            "max_billable_calls": 1,
            "max_input_tokens": 1,
            "max_output_tokens": 1,
        },
    )

    queued = service.start(created.job_id, request)

    assert queued.enforce_cumulative_budget is False
    assert service.store.read(created.job_id).enforce_cumulative_budget is False
    captured: dict[str, object] = {}

    def fake_budgeted_provider(*args: object, **kwargs: object) -> object:
        captured["args"] = args
        captured.update(kwargs)
        return object()

    monkeypatch.setattr(
        "backend.services.literature.production_jobs.BudgetedRoutedProvider",
        fake_budgeted_provider,
    )
    service._real_executor(created.job_id, queued)

    assert captured["enforce_cumulative_budget"] is False


def test_mock_start_rejects_disabled_cumulative_budget_enforcement() -> None:
    with pytest.raises(ValueError, match="requires DeepSeek"):
        LiteratureJobStartRequest(
            mode="mock-local",
            enforce_cumulative_budget=False,
        )


def test_ai_final_pipeline_requires_deepseek_and_explicit_delegation() -> None:
    budget = {
        "max_billable_calls": 10,
        "max_input_tokens": 100_000,
        "max_output_tokens": 20_000,
    }
    with pytest.raises(ValueError, match="requires DeepSeek"):
        LiteratureJobStartRequest(
            mode="mock-local",
            target_stage="stage4b_ai",
        )
    with pytest.raises(ValueError, match="confirm_ai_final_review"):
        LiteratureJobStartRequest(
            mode="deepseek",
            target_stage="stage4b_ai",
            confirm_real_api=True,
            budget=budget,
        )
    request = LiteratureJobStartRequest(
        mode="deepseek",
        target_stage="stage4b_ai",
        confirm_real_api=True,
        confirm_ai_final_review=True,
        budget=budget,
    )
    assert request.target_stage.value == "stage4b_ai"


def test_production_routing_profile_disables_default_pro_reasoning(
    tmp_path: Path,
) -> None:
    router = _ProductionProfileRouter(
        _settings(tmp_path),
        "journal-flash-plus-pro-disabled",
    )
    decision = router.route(
        TaskContext(
            task_type=TaskType.LITERATURE_SECTION_MAP,
            document_id="LIT-TEST",
            input_token_estimate=5000,
            complexity=TaskComplexity.COMPLEX,
            risk_level=RiskLevel.MEDIUM,
            has_ambiguous_fields=True,
        )
    )
    assert decision.model_tier.value == "pro"
    assert decision.thinking_mode == ThinkingMode.DISABLED
    assert decision.reasoning_effort is None
    assert decision.route_override is True


@pytest.mark.parametrize(
    ("document_type", "expected_profile"),
    [
        (DocumentType.JOURNAL_ARTICLE, "journal-flash-plus-pro-disabled"),
        (DocumentType.PATENT, "patent-pro-disabled-with-medium-inheritance-only"),
        (
            DocumentType.MASTER_THESIS,
            "thesis-local-projection-pro-disabled-with-medium-cross-chapter",
        ),
    ],
)
def test_job_start_applies_default_production_routing_profile(
    tmp_path: Path,
    document_type: DocumentType,
    expected_profile: str,
) -> None:
    service = LiteratureProductionJobService(_settings(tmp_path))
    created = service.create(
        content=("Native text sample and method evidence. " * 80).encode(),
        filename="source.txt",
        title="Source",
        document_type=document_type,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )

    queued = service.start(
        created.job_id,
        LiteratureJobStartRequest(mode="mock-local", target_stage="stage2"),
    )

    assert queued.routing_profile == expected_profile


def test_batch_contract_rejects_document_budgets_above_aggregate() -> None:
    with pytest.raises(ValueError, match="exceeds aggregate"):
        LiteratureBatchCreateRequest(
            job_ids=["JOB-AAAAAAAAAAAAAAAAAAAA"],
            mode="deepseek",
            target_stage="stage3a",
            confirm_real_api=True,
            aggregate_budget={
                "max_billable_calls": 5,
                "max_input_tokens": 50_000,
                "max_output_tokens": 10_000,
            },
            document_budgets={
                "JOB-AAAAAAAAAAAAAAAAAAAA": {
                    "max_billable_calls": 6,
                    "max_input_tokens": 50_000,
                    "max_output_tokens": 10_000,
                }
            },
        )


def test_deepseek_batch_can_disable_cumulative_budget_enforcement() -> None:
    request = LiteratureBatchCreateRequest(
        job_ids=["JOB-AAAAAAAAAAAAAAAAAAAA"],
        mode="deepseek",
        target_stage="stage3a",
        confirm_real_api=True,
        enforce_cumulative_budget=False,
        aggregate_budget={
            "max_billable_calls": 1,
            "max_input_tokens": 1,
            "max_output_tokens": 1,
        },
        document_budgets={
            "JOB-AAAAAAAAAAAAAAAAAAAA": {
                "max_billable_calls": 10,
                "max_input_tokens": 100_000,
                "max_output_tokens": 20_000,
            }
        },
    )

    assert request.enforce_cumulative_budget is False


def test_mock_batch_rejects_disabled_cumulative_budget_enforcement() -> None:
    with pytest.raises(ValueError, match="requires DeepSeek"):
        LiteratureBatchCreateRequest(
            job_ids=["JOB-AAAAAAAAAAAAAAAAAAAA"],
            mode="mock-local",
            enforce_cumulative_budget=False,
        )


def test_batch_runs_native_text_jobs_and_writes_quality_report(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    jobs = LiteratureProductionJobService(settings)
    created = jobs.create(
        content=("Sample A waterborne polyurethane procedure. " * 80).encode(),
        filename="batch.txt",
        title="Batch article",
        document_type=DocumentType.JOURNAL_ARTICLE,
        language=DocumentLanguage.EN,
        rights_confirmed=True,
    )
    batches = LiteratureProductionBatchService(settings)
    batch = batches.create(
        LiteratureBatchCreateRequest(
            job_ids=[created.job_id],
            mode="mock-local",
            target_stage="stage2",
        )
    )
    batches.queue(batch.batch_id)
    completed = batches.run(batch.batch_id)

    assert completed.status in {"completed", "completed_with_issues"}
    assert completed.items[0].quality_gate in {"valid", "review_required"}
    assert completed.aggregate_usage["billable_calls"] == 0
    assert completed.report_path is not None
    assert Path(completed.report_path).is_file()


def test_batch_continues_after_independent_document_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _settings(tmp_path)
    jobs = LiteratureProductionJobService(settings)
    records = [
        jobs.create(
            content=(f"Document {index} sample and method. " * 80).encode(),
            filename=f"batch-{index}.txt",
            title=f"Batch {index}",
            document_type=DocumentType.JOURNAL_ARTICLE,
            language=DocumentLanguage.EN,
            rights_confirmed=True,
        )
        for index in range(2)
    ]
    batches = LiteratureProductionBatchService(settings)
    batch = batches.create(
        LiteratureBatchCreateRequest(
            job_ids=[record.job_id for record in records],
            mode="mock-local",
            target_stage="stage2",
        )
    )

    def fake_run_item(batch_id: str, job_id: str) -> None:
        if job_id == records[0].job_id:
            raise RuntimeError("isolated failure")
        batches._set_item(
            batch_id,
            job_id,
            status="completed",
            quality_gate="valid",
            usage={"billable_calls": 0, "input_tokens": 0, "output_tokens": 0},
        )

    monkeypatch.setattr(batches, "_run_item", fake_run_item)
    batches.queue(batch.batch_id)
    completed = batches.run(batch.batch_id)

    assert completed.status == "completed_with_issues"
    assert [item.status for item in completed.items] == ["failed", "completed"]


def test_catalog_searches_only_selected_formal_entity_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    service = LiteratureCatalogService(_settings(tmp_path))
    package = {
        "document": {
            "document_id": "LIT-ABC",
            "title": "PU Article",
            "document_type": "journal_article",
            "primary_language": "en",
            "sha256": "a" * 64,
        },
        "samples": [{"sample_id": "SMP-1", "sample_code": "WPU-1"}],
        "formulation_facts": [{"fact_id": "FACT-1", "field_code": "polyol_mass", "raw_value": 10}],
        "measurements": [],
    }
    monkeypatch.setattr(
        service,
        "_packages",
        lambda: [("LIT-ABC", tmp_path / "active", package)],
    )

    result = service.search_facts(
        entity_type="formulation_facts",
        document_id="LIT-ABC",
        query="polyol",
        offset=0,
        limit=20,
    )

    assert result.total == 1
    assert result.items[0]["entity_id"] == "FACT-1"


def test_catalog_accepts_hash_bound_legacy_canary_stage3c(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    document_id = "LIT-LEGACY000001"
    root = settings.literature_v2_stage3c_root / "real" / document_id
    active = root / "revisions" / "canary-r1"
    active.mkdir(parents=True)
    package = {
        "document": {
            "document_id": document_id,
            "title": "Legacy Canary",
            "document_type": "journal_article",
            "primary_language": "en",
            "sha256": "a" * 64,
        },
        "samples": [{"sample_id": "SMP-1"}],
    }
    files = {
        "artifact_manifest.json": {},
        "artifact_validation.json": {
            "issues": [],
            "status": "valid",
            "valid": True,
            "version": "canary-stage3c-validator-v1",
        },
        "derived_feature_assessment.jsonl": "",
        "derived_feature_trace_audit.json": {},
        "normalization_records.jsonl": "",
        "normalized_document_package.json": package,
        "resume_proof.json": {},
        "stage3c_checkpoint.json": {},
        "stage3c_report.json": {"status": "valid"},
    }
    for name, payload in files.items():
        path = active / name
        if isinstance(payload, str):
            path.write_text(payload, encoding="utf-8")
        else:
            path.write_text(json.dumps(payload), encoding="utf-8")
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in active.iterdir()
        if path.is_file()
    }
    (root / "stage3c_active_revision.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "active_artifact_dir": "revisions/canary-r1",
                "active_artifact_hashes": hashes,
            }
        ),
        encoding="utf-8",
    )

    result = LiteratureCatalogService(settings).list_documents()

    assert result.total == 1
    assert result.items[0].document_id == document_id


def test_catalog_rejects_tampered_legacy_canary_stage3c(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    document_id = "LIT-LEGACY000002"
    root = settings.literature_v2_stage3c_root / "real" / document_id
    active = root / "revisions" / "canary-r1"
    active.mkdir(parents=True)
    required = {
        "artifact_manifest.json": {},
        "artifact_validation.json": {
            "issues": [],
            "status": "valid",
            "valid": True,
            "version": "canary-stage3c-validator-v1",
        },
        "derived_feature_assessment.jsonl": "",
        "derived_feature_trace_audit.json": {},
        "normalization_records.jsonl": "",
        "normalized_document_package.json": {"document": {"document_id": document_id}},
        "resume_proof.json": {},
        "stage3c_checkpoint.json": {},
        "stage3c_report.json": {"status": "valid"},
    }
    for name, payload in required.items():
        path = active / name
        path.write_text(
            payload if isinstance(payload, str) else json.dumps(payload),
            encoding="utf-8",
        )
    hashes = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in active.iterdir()
        if path.is_file()
    }
    (root / "stage3c_active_revision.json").write_text(
        json.dumps(
            {
                "document_id": document_id,
                "active_artifact_dir": "revisions/canary-r1",
                "active_artifact_hashes": hashes,
            }
        ),
        encoding="utf-8",
    )
    (active / "normalized_document_package.json").write_text(
        json.dumps({"document": {"document_id": "LIT-TAMPERED"}}),
        encoding="utf-8",
    )

    assert LiteratureCatalogService(settings).list_documents().total == 0
