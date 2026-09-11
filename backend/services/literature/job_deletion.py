"""Fail-closed deletion of uploaded literature tasks and document-scoped state."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from sqlalchemy import or_
from sqlmodel import Session, col, select

from backend.core.config import Settings
from backend.domain.literature_jobs import (
    LiteratureBatchRecord,
    LiteratureBatchStatus,
    LiteratureJobDeleteResponse,
    LiteratureJobRecord,
    LiteratureJobStatus,
)
from backend.domain.models import (
    DocumentMetadataExtractionRecord,
    ExtractionJob,
    ExtractionReviewRecord,
    FieldExtractionRecord,
    KnowledgeDocument,
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureExperimentExtractionRecord,
    LiteratureRelease,
)
from backend.services.literature.production_batches import LiteratureBatchStore
from backend.services.literature.production_jobs import (
    _STORE_LOCK,
    LiteratureJobError,
    LiteratureProductionJobService,
)
from backend.services.vector_store import ChromaVectorStore

_ACTIVE_STATUSES = {
    LiteratureJobStatus.PREFLIGHTING,
    LiteratureJobStatus.QUEUED,
    LiteratureJobStatus.RUNNING,
}


class LiteratureJobDeletionService:
    """Purge one immutable source so uploading the same bytes starts from scratch."""

    def __init__(
        self,
        settings: Settings,
        *,
        session: Session | None = None,
        vector_store: ChromaVectorStore | None = None,
    ) -> None:
        self.settings = settings
        self.session = session
        self.vector_store = vector_store
        self.jobs = LiteratureProductionJobService(settings)

    def delete(self, job_id: str) -> LiteratureJobDeleteResponse:
        with _STORE_LOCK:
            selected = self.jobs.store.read(job_id)
            related = [
                record
                for record in self.jobs.store.list().items
                if record.source_sha256 == selected.source_sha256
            ]
            self._validate_inactive(related)
            batches = self._related_batches({record.job_id for record in related})
            self._validate_batches_inactive(batches)
            document_ids = sorted({record.document_id for record in related})

            vector_collections = self._purge_vectors(document_ids, selected.source_sha256)
            database_rows = self._purge_database(document_ids, selected.source_sha256)
            removed_path_count = self._purge_files(related, batches, document_ids)

            return LiteratureJobDeleteResponse(
                job_id=selected.job_id,
                document_id=selected.document_id,
                previous_status=selected.status,
                deleted_job_ids=sorted(record.job_id for record in related),
                deleted_batch_ids=sorted(batch.batch_id for batch in batches),
                deleted_document_ids=document_ids,
                removed_path_count=removed_path_count,
                database_rows_deleted=database_rows,
                vector_collections_cleaned=vector_collections,
            )

    def _validate_inactive(self, records: list[LiteratureJobRecord]) -> None:
        for record in records:
            if record.status in _ACTIVE_STATUSES:
                raise LiteratureJobError(
                    f"Job {record.job_id} cannot be deleted while status is "
                    f"{record.status.value}"
                )
            if self.jobs.active_stage_locks(record):
                raise LiteratureJobError(
                    f"An active stage run.lock prevents deletion of {record.job_id}"
                )

    def _related_batches(self, job_ids: set[str]) -> list[LiteratureBatchRecord]:
        return [
            batch
            for batch in LiteratureBatchStore(self.settings).list().items
            if any(item.job_id in job_ids for item in batch.items)
        ]

    def _validate_batches_inactive(self, batches: list[LiteratureBatchRecord]) -> None:
        for batch in batches:
            if batch.status in {
                LiteratureBatchStatus.QUEUED,
                LiteratureBatchStatus.RUNNING,
            }:
                raise LiteratureJobError(
                    f"Active batch {batch.batch_id} prevents deletion of its source job"
                )

    def _purge_vectors(self, document_ids: list[str], source_sha256: str) -> list[str]:
        if self.vector_store is None:
            return []
        targets = {
            (collection_name, document_id)
            for document_id in document_ids
            for collection_name in (
                "literature_chunks",
                "literature_chunks_real",
                "literature_formal_entities",
            )
        }
        if self.session is not None:
            for document in self._knowledge_documents(document_ids, source_sha256):
                targets.add((document.collection_name, document.document_id))
        for collection_name, document_id in sorted(targets):
            self.vector_store.delete_document(
                collection_name=collection_name,
                document_id=document_id,
            )
        return sorted({collection_name for collection_name, _ in targets})

    def _purge_database(
        self,
        document_ids: list[str],
        source_sha256: str,
    ) -> dict[str, int]:
        if self.session is None:
            return {}
        counts: dict[str, int] = {}
        try:
            knowledge_documents = self._knowledge_documents(document_ids, source_sha256)
            self._delete_rows("knowledge_documents", knowledge_documents, counts)
            self._delete_review_rows(document_ids, counts)
            self._delete_rows(
                "literature_entities",
                list(
                    self.session.exec(
                        select(LiteratureEntityRecord).where(
                            col(LiteratureEntityRecord.document_id).in_(document_ids)
                        )
                    ).all()
                ),
                counts,
            )
            self._delete_rows(
                "literature_evidence",
                list(
                    self.session.exec(
                        select(LiteratureEvidenceRecord).where(
                            col(LiteratureEvidenceRecord.document_id).in_(document_ids)
                        )
                    ).all()
                ),
                counts,
            )
            self._delete_rows(
                "literature_releases",
                list(
                    self.session.exec(
                        select(LiteratureRelease).where(
                            col(LiteratureRelease.document_id).in_(document_ids)
                        )
                    ).all()
                ),
                counts,
            )
            self.session.commit()
        except Exception:
            self.session.rollback()
            raise
        return counts

    def _knowledge_documents(
        self,
        document_ids: list[str],
        source_sha256: str,
    ) -> list[KnowledgeDocument]:
        if self.session is None:
            return []
        rows = list(
            self.session.exec(
                select(KnowledgeDocument).where(
                    or_(
                        col(KnowledgeDocument.content_sha256) == source_sha256,
                        col(KnowledgeDocument.document_id).in_(document_ids),
                    )
                )
            ).all()
        )
        return list({row.document_id: row for row in rows}.values())

    def _delete_review_rows(self, document_ids: list[str], counts: dict[str, int]) -> None:
        assert self.session is not None
        metadata_rows = list(
            self.session.exec(
                select(DocumentMetadataExtractionRecord).where(
                    col(DocumentMetadataExtractionRecord.document_id).in_(document_ids)
                )
            ).all()
        )
        experiment_rows = list(
            self.session.exec(
                select(LiteratureExperimentExtractionRecord).where(
                    col(LiteratureExperimentExtractionRecord.document_id).in_(document_ids)
                )
            ).all()
        )
        extraction_ids = {
            *(row.extraction_id for row in metadata_rows),
            *(row.extraction_id for row in experiment_rows),
        }
        for extraction_id in extraction_ids:
            self._delete_rows(
                "field_extractions",
                list(
                    self.session.exec(
                        select(FieldExtractionRecord).where(
                            FieldExtractionRecord.extraction_id == extraction_id
                        )
                    ).all()
                ),
                counts,
            )
            self._delete_rows(
                "extraction_reviews",
                list(
                    self.session.exec(
                        select(ExtractionReviewRecord).where(
                            ExtractionReviewRecord.extraction_id == extraction_id
                        )
                    ).all()
                ),
                counts,
            )
        self._delete_rows("document_metadata_extractions", metadata_rows, counts)
        self._delete_rows("literature_experiment_extractions", experiment_rows, counts)
        self._delete_rows(
            "extraction_jobs",
            list(
                self.session.exec(
                    select(ExtractionJob).where(col(ExtractionJob.document_id).in_(document_ids))
                ).all()
            ),
            counts,
        )

    def _delete_rows(
        self,
        name: str,
        rows: list[Any],
        counts: dict[str, int],
    ) -> None:
        assert self.session is not None
        for row in rows:
            self.session.delete(row)
        if rows:
            counts[name] = counts.get(name, 0) + len(rows)

    def _purge_files(
        self,
        records: list[LiteratureJobRecord],
        batches: list[LiteratureBatchRecord],
        document_ids: list[str],
    ) -> int:
        paths: set[Path] = set()
        for record in records:
            paths.add(self.jobs.store.path(record.job_id).parent)
        batch_store = LiteratureBatchStore(self.settings)
        for batch in batches:
            paths.add(batch_store.path(batch.batch_id).parent)
        roots = (
            self.settings.literature_upload_root,
            self.settings.literature_v2_parsed_root,
            self.settings.literature_v2_stage2_root,
            self.settings.literature_v2_stage3a_root,
            self.settings.literature_v2_stage3b_root,
            self.settings.literature_v2_stage3c_root,
            self.settings.literature_v2_stage4a_root,
            self.settings.literature_v2_stage4a2_root,
            self.settings.literature_v2_stage4b_root,
            self.settings.literature_v2_reports_root,
            self.settings.literature_v2_dry_run_reports_root,
            self.settings.literature_release_root,
        )
        for root in roots:
            if not root.is_dir():
                continue
            for document_id in document_ids:
                direct = root / document_id
                if direct.exists():
                    paths.add(direct)
                paths.update(path for path in root.rglob(document_id) if path.exists())

        existing_paths = [path for path in paths if path.exists()]
        for path in existing_paths:
            self._validate_deletion_path(path, roots)
            if path.is_symlink():
                raise LiteratureJobError(f"Refusing to follow deletion symlink: {path}")

        removed = 0
        for path in sorted(existing_paths, key=lambda item: len(item.parts), reverse=True):
            if not path.exists():
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
            removed += 1
        return removed

    def _validate_deletion_path(self, path: Path, roots: tuple[Path, ...]) -> None:
        resolved = path.resolve(strict=False)
        allowed_roots = [self.settings.literature_job_root.resolve(strict=False)]
        allowed_roots.extend(root.resolve(strict=False) for root in roots)
        if not any(root in resolved.parents for root in allowed_roots):
            raise LiteratureJobError(f"Unsafe literature deletion target: {path}")
