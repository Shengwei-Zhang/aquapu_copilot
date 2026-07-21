"""Persistence boundary for queryable extraction review records."""

from sqlmodel import Session, col, select

from backend.domain.models import (
    DocumentMetadataExtractionRecord,
    ExtractionReviewRecord,
    FieldExtractionRecord,
    LiteratureExperimentExtractionRecord,
)


class ExtractionReviewRepository:
    """Store review queue records separately from approved experiments."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def upsert_metadata(self, records: list[DocumentMetadataExtractionRecord]) -> None:
        for record in records:
            self._session.merge(record)
        self._session.commit()

    def upsert_experiments(
        self,
        experiments: list[LiteratureExperimentExtractionRecord],
        fields: list[FieldExtractionRecord],
    ) -> None:
        for experiment in experiments:
            self._session.merge(experiment)
        for field in fields:
            self._session.merge(field)
        self._session.commit()

    def add_review(self, review: ExtractionReviewRecord) -> None:
        self._session.add(review)
        metadata = self._session.get(
            DocumentMetadataExtractionRecord,
            review.extraction_id,
        )
        if metadata is not None:
            metadata.review_status = review.status
            metadata.reviewed_by = review.reviewed_by
            metadata.reviewed_at = review.reviewed_at
            if review.reviewed_value_json is not None:
                metadata.reviewed_value_json = review.reviewed_value_json
            self._session.add(metadata)
        if review.field_path is None:
            experiment = self._session.get(
                LiteratureExperimentExtractionRecord,
                review.extraction_id,
            )
            if experiment is not None:
                experiment.review_status = review.status
                experiment.reviewed_by = review.reviewed_by
                experiment.reviewed_at = review.reviewed_at
                self._session.add(experiment)
                fields = self._session.exec(
                    select(FieldExtractionRecord).where(
                        col(FieldExtractionRecord.extraction_id) == review.extraction_id
                    )
                ).all()
                for field in fields:
                    field.review_status = review.status
                    self._session.add(field)
        else:
            reviewed_field = self._session.exec(
                select(FieldExtractionRecord).where(
                    col(FieldExtractionRecord.extraction_id) == review.extraction_id,
                    col(FieldExtractionRecord.field_path) == review.field_path,
                )
            ).first()
            if reviewed_field is not None:
                reviewed_field.review_status = review.status
                if review.reviewed_value_json is not None:
                    reviewed_field.normalized_value_json = review.reviewed_value_json
                self._session.add(reviewed_field)
        self._session.commit()

    def experiment_records(
        self,
        *,
        status: str | None = None,
    ) -> list[LiteratureExperimentExtractionRecord]:
        statement = select(LiteratureExperimentExtractionRecord)
        if status:
            statement = statement.where(
                col(LiteratureExperimentExtractionRecord.review_status) == status
            )
        return list(self._session.exec(statement).all())

    def fields_for_extraction(self, extraction_id: str) -> list[FieldExtractionRecord]:
        return list(
            self._session.exec(
                select(FieldExtractionRecord).where(
                    col(FieldExtractionRecord.extraction_id) == extraction_id
                )
            ).all()
        )
