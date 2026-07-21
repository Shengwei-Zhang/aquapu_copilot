"""Evidence-grounded R&D assistant API."""

from typing import Annotated

from fastapi import APIRouter, Depends
from sqlmodel import Session

from backend.api.dependencies import get_llm_client, get_vector_store
from backend.core.config import get_settings
from backend.core.database import get_session
from backend.domain.assistant import AssistantQueryRequest, AssistantQueryResponse
from backend.llm.base import LLMClient
from backend.repositories.experiment_repository import ExperimentRepository
from backend.services.rag_service import answer_query
from backend.services.vector_store import ChromaVectorStore

router = APIRouter(prefix="/assistant", tags=["assistant"])

SessionDependency = Annotated[Session, Depends(get_session)]
VectorStoreDependency = Annotated[ChromaVectorStore, Depends(get_vector_store)]
LLMDependency = Annotated[LLMClient, Depends(get_llm_client)]


@router.post("/query", response_model=AssistantQueryResponse)
def query_assistant(
    request: AssistantQueryRequest,
    session: SessionDependency,
    vector_store: VectorStoreDependency,
    llm_client: LLMDependency,
) -> AssistantQueryResponse:
    """Route and answer using only indexed documents and structured records."""

    return answer_query(
        request,
        experiment_repository=ExperimentRepository(session),
        vector_store=vector_store,
        generation_client=llm_client if get_settings().llm_provider != "mock" else None,
    )
