"""Application health endpoint."""

from typing import Literal

from fastapi import APIRouter
from pydantic import BaseModel

from backend.core.config import get_settings

router = APIRouter(tags=["health"])


class HealthResponse(BaseModel):
    """Public service health information."""

    status: Literal["ok"]
    service: str
    environment: str
    llm_provider: str
    generation_ready: bool
    embedding_provider: str
    public_demo: bool


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Report process availability and non-secret runtime configuration."""

    settings = get_settings()
    return HealthResponse(
        status="ok",
        service="aquapu-copilot-backend",
        environment=settings.app_env,
        llm_provider=settings.llm_provider,
        generation_ready=(
            settings.llm_provider == "mock"
            or (
                settings.llm_provider == "deepseek"
                and bool(settings.deepseek_api_key)
                and bool(settings.deepseek_flash_model)
                and bool(settings.deepseek_pro_model)
            )
            or settings.llm_provider in {"openai", "azure_openai"}
        ),
        embedding_provider=settings.embedding_provider,
        public_demo=settings.public_demo,
    )
