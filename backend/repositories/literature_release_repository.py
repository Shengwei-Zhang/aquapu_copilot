"""Transactional persistence for reviewed Literature V2 releases."""

from __future__ import annotations

from sqlmodel import Session, col, select

from backend.domain.models import (
    LiteratureEntityRecord,
    LiteratureEvidenceRecord,
    LiteratureRelease,
)


class LiteratureReleaseRepository:
    def __init__(self, session: Session) -> None:
        self._session = session

    def by_document_package(
        self,
        document_id: str,
        package_sha256: str,
    ) -> LiteratureRelease | None:
        return self._session.exec(
            select(LiteratureRelease).where(
                LiteratureRelease.document_id == document_id,
                LiteratureRelease.package_sha256 == package_sha256,
            )
        ).first()

    def get(self, release_id: str) -> LiteratureRelease | None:
        return self._session.get(LiteratureRelease, release_id)

    def list_releases(self) -> list[LiteratureRelease]:
        return list(
            self._session.exec(
                select(LiteratureRelease).order_by(col(LiteratureRelease.created_at).desc())
            ).all()
        )

    def releases_for_document(self, document_id: str) -> list[LiteratureRelease]:
        return list(
            self._session.exec(
                select(LiteratureRelease).where(
                    LiteratureRelease.document_id == document_id
                )
            ).all()
        )

    def replace_release(
        self,
        release: LiteratureRelease,
        entities: list[LiteratureEntityRecord],
        evidence: list[LiteratureEvidenceRecord],
    ) -> None:
        self._session.add(release)
        self._session.flush()
        for entity_record in entities:
            self._session.add(entity_record)
        for evidence_record in evidence:
            self._session.add(evidence_record)
        self._session.commit()

    def update_release(self, release: LiteratureRelease) -> None:
        self._session.add(release)
        self._session.commit()

    def replace_release_contents(
        self,
        release: LiteratureRelease,
        entities: list[LiteratureEntityRecord],
        evidence: list[LiteratureEvidenceRecord],
    ) -> None:
        """Replace derived release rows while preserving the immutable release ID."""

        for entity_row in self.entities_for_release(release.release_id):
            self._session.delete(entity_row)
        for evidence_row in self.evidence_for_release(release.release_id):
            self._session.delete(evidence_row)
        self._session.flush()
        self._session.add(release)
        for entity_row in entities:
            self._session.add(entity_row)
        for evidence_row in evidence:
            self._session.add(evidence_row)
        self._session.commit()

    def activate_release(self, release: LiteratureRelease) -> None:
        for previous in self.releases_for_document(release.document_id):
            if previous.release_id != release.release_id and previous.status == "released":
                previous.status = "superseded"
                self._session.add(previous)
        release.status = "released"
        self._session.add(release)
        self._session.commit()

    def search_entities(
        self,
        *,
        query: str | None,
        document_id: str | None,
        entity_type: str | None,
        limit: int,
    ) -> list[LiteratureEntityRecord]:
        statement = (
            select(LiteratureEntityRecord)
            .join(
                LiteratureRelease,
                col(LiteratureEntityRecord.release_id) == col(LiteratureRelease.release_id),
            )
            .where(LiteratureRelease.status == "released")
        )
        if document_id:
            statement = statement.where(LiteratureEntityRecord.document_id == document_id)
        if entity_type:
            statement = statement.where(LiteratureEntityRecord.entity_type == entity_type)
        if query:
            statement = statement.where(
                col(LiteratureEntityRecord.searchable_text).contains(query)
            )
        statement = statement.order_by(
            col(LiteratureEntityRecord.document_id),
            col(LiteratureEntityRecord.entity_type),
            col(LiteratureEntityRecord.entity_id),
        ).limit(limit)
        return list(self._session.exec(statement).all())

    def evidence_for_release(self, release_id: str) -> list[LiteratureEvidenceRecord]:
        return list(
            self._session.exec(
                select(LiteratureEvidenceRecord).where(
                    LiteratureEvidenceRecord.release_id == release_id
                )
            ).all()
        )

    def entities_for_release(self, release_id: str) -> list[LiteratureEntityRecord]:
        return list(
            self._session.exec(
                select(LiteratureEntityRecord).where(
                    LiteratureEntityRecord.release_id == release_id
                )
            ).all()
        )
