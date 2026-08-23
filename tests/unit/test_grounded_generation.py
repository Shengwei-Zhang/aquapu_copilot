"""Generated RAG answers must use retrieved source identifiers."""

import json
from typing import Any

from pydantic import BaseModel
from sqlmodel import Session

from backend.domain.assistant import AssistantQueryRequest
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.rag_service import answer_query


class EmptyVectorStore:
    def query(self, question: str, *, top_k: int) -> list[Any]:
        del question, top_k
        return []


class GroundedGenerator:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        return ""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> BaseModel:
        del system_prompt, user_prompt
        return response_model.model_validate(
            {
                "conclusion": "The cited experiment has the highest measured value.",
                "experiment_evidence": ["Observed result from the cited experiment."],
                "literature_evidence": [],
                "conflicting_or_missing_evidence": "No independent literature evidence.",
                "suggested_verification": ["Repeat the measurement."],
                "cited_source_ids": ["NOT-RETRIEVED"],
            }
        )


class ValidGroundedGenerator:
    def generate_text(self, system_prompt: str, user_prompt: str) -> str:
        del system_prompt, user_prompt
        return ""

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: type[BaseModel],
    ) -> BaseModel:
        del system_prompt
        source_id = json.loads(user_prompt)["allowed_source_ids"][0]
        return response_model.model_validate(
            {
                "conclusion": "The selected record has the highest measured value.",
                "experiment_evidence": ["Observed result."],
                "literature_evidence": [],
                "conflicting_or_missing_evidence": "Independent evidence is limited.",
                "suggested_verification": ["Repeat the measurement."],
                "cited_source_ids": [source_id],
            }
        )


def test_generation_is_rejected_when_citation_is_not_retrieved(db_session: Session) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=6))
    response = answer_query(
        AssistantQueryRequest(question="Which experiment has the highest wet peel?"),
        experiment_repository=ExperimentRepository(db_session),
        vector_store=EmptyVectorStore(),  # type: ignore[arg-type]
        generation_client=GroundedGenerator(),  # type: ignore[arg-type]
    )

    assert response.sources
    assert response.conclusion.startswith("The structured dataset")


def test_generated_conclusion_has_visible_source_identifier(db_session: Session) -> None:
    seed_demo_experiments(db_session, generate_demo_experiments(count=6))
    response = answer_query(
        AssistantQueryRequest(
            question="Which experiment has the highest wet peel?",
            corpus_source="synthetic",
        ),
        experiment_repository=ExperimentRepository(db_session),
        vector_store=EmptyVectorStore(),  # type: ignore[arg-type]
        generation_client=ValidGroundedGenerator(),  # type: ignore[arg-type]
    )

    assert response.generation_status == "deepseek_generated"
    assert response.sources
    assert f"[{response.sources[0].source_id}]" in response.conclusion
    assert response.experiment_evidence != ["Observed result."]
    assert "highest available" in response.experiment_evidence[0]
    assert "## Structured evidence from reviewed records" in response.rendered_markdown
