"""FastAPI application entrypoint."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from backend.api.admin import router as admin_router
from backend.api.health import router as health_router
from backend.api.routers.assistant import router as assistant_router
from backend.api.routers.documents import router as documents_router
from backend.api.routers.experiments import router as experiments_router
from backend.api.routers.extraction_reviews import router as extraction_reviews_router
from backend.api.routers.literature import router as literature_router
from backend.api.routers.pilot_literature import router as pilot_literature_router
from backend.api.routers.property_models import router as property_models_router
from backend.api.routers.recommendations import router as recommendations_router
from backend.api.routers.report_extraction import router as report_extraction_router
from backend.api.routers.reports import router as reports_router
from backend.core.config import get_settings
from backend.core.database import init_db
from backend.core.logging import configure_logging


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    configure_logging(settings.log_level)
    init_db()
    logging.getLogger(__name__).info("AquaPU Copilot backend started")
    yield
    logging.getLogger(__name__).info("AquaPU Copilot backend stopped")


def create_app() -> FastAPI:
    """Create a configured API application."""

    application = FastAPI(
        title="AquaPU Copilot API",
        version="0.1.0",
        description="Traceable research support for waterborne polyurethane R&D.",
        lifespan=lifespan,
    )
    application.include_router(admin_router)
    application.include_router(health_router, prefix="/api/v1")
    application.include_router(experiments_router, prefix="/api/v1")
    application.include_router(documents_router, prefix="/api/v1")
    application.include_router(assistant_router, prefix="/api/v1")
    application.include_router(property_models_router, prefix="/api/v1")
    application.include_router(recommendations_router, prefix="/api/v1")
    application.include_router(reports_router, prefix="/api/v1")
    application.include_router(report_extraction_router, prefix="/api/v1")
    application.include_router(extraction_reviews_router, prefix="/api/v1")
    application.include_router(pilot_literature_router, prefix="/api/v1")
    application.include_router(literature_router, prefix="/api/v1")
    return application


app = create_app()
