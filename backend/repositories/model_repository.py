"""Persistence for model cards and artifact inventory."""

from sqlmodel import Session, col, func, select

from backend.domain.modeling import ModelCard, ModelDataSource, ModelListResponse, ModelSummary
from backend.domain.models import TrainedModel


class ModelRepository:
    """Store model metadata in SQLite while artifacts remain on disk."""

    def __init__(self, session: Session) -> None:
        self._session = session

    def save(self, card: ModelCard) -> None:
        """Persist a completed model card."""

        self._session.add(
            TrainedModel(
                model_id=card.model_id,
                target=card.target,
                model_scope=card.model_scope,
                selected_algorithm=card.selected_algorithm,
                created_at=card.created_at,
                sample_count=card.sample_count,
                baseline_outperformed=card.baseline_outperformed,
                artifact_path=card.artifact_path,
                model_card_json=card.model_dump_json(),
            )
        )
        self._session.commit()

    def get(self, model_id: str) -> ModelCard | None:
        """Return a persisted model card."""

        record = self._session.get(TrainedModel, model_id)
        return ModelCard.model_validate_json(record.model_card_json) if record else None

    def list_models(self) -> ModelListResponse:
        """Return compact model inventory."""

        summaries = self._session.exec(
            select(
                TrainedModel,
                func.coalesce(
                    func.json_extract(TrainedModel.model_card_json, "$.data_source"), "synthetic"
                ),
            ).order_by(col(TrainedModel.created_at).desc())
        ).all()
        return ModelListResponse(
            total=len(summaries),
            items=[
                ModelSummary(
                    model_id=record.model_id,
                    target=record.target,
                    model_scope=record.model_scope,
                    data_source=data_source,
                    selected_algorithm=record.selected_algorithm,
                    created_at=record.created_at,
                    sample_count=record.sample_count,
                    baseline_outperformed=record.baseline_outperformed,
                )
                for record, data_source in summaries
            ],
        )

    def latest_for_target(
        self,
        target: str,
        model_scope: str = "pre_experiment",
        data_source: ModelDataSource = "synthetic",
    ) -> ModelCard | None:
        """Return the newest compatible model card for recommendation ranking."""

        record = self._session.exec(
            select(TrainedModel)
            .where(
                TrainedModel.target == target,
                TrainedModel.model_scope == model_scope,
                func.coalesce(
                    func.json_extract(TrainedModel.model_card_json, "$.data_source"), "synthetic"
                )
                == data_source,
            )
            .order_by(col(TrainedModel.created_at).desc())
        ).first()
        return ModelCard.model_validate_json(record.model_card_json) if record else None
