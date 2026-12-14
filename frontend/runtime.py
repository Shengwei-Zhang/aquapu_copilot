"""Single-process bootstrap used by Streamlit Community Cloud."""

import logging
import threading
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import uvicorn
from sqlmodel import Session

from backend.core.config import get_settings
from backend.core.database import get_engine, init_db
from backend.domain.documents import DocumentMetadata
from backend.domain.modeling import TrainModelRequest
from backend.llm import create_llm_client
from backend.repositories.document_repository import DocumentRepository
from backend.repositories.experiment_repository import ExperimentRepository
from backend.repositories.model_repository import ModelRepository
from backend.services.demo_data import generate_demo_experiments
from backend.services.demo_seed import seed_demo_experiments
from backend.services.document_ingestion import ingest_knowledge_document
from backend.services.modeling_service import train_property_model
from backend.services.vector_store import ChromaVectorStore

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SECRET_KEYS = {
    "APP_ENV",
    "PUBLIC_DEMO",
    "SINGLE_PROCESS_MODE",
    "BOOTSTRAP_DEMO_DATA",
    "DATABASE_URL",
    "CHROMA_PERSIST_DIR",
    "MODEL_ARTIFACT_DIR",
    "REPORT_ARTIFACT_DIR",
    "UPLOAD_DIR",
    "LLM_PROVIDER",
    "LLM_MODEL",
    "EMBEDDING_PROVIDER",
    "EMBEDDING_MODEL",
    "DEEPSEEK_API_KEY",
    "DEEPSEEK_BASE_URL",
}


def apply_secrets_to_environment(secrets: Mapping[str, Any]) -> None:
    """Expose an allowlist of Streamlit secrets to Pydantic settings."""

    import os

    for key in SECRET_KEYS:
        value = secrets.get(key)
        if value is not None and key not in os.environ:
            os.environ[key] = str(value)
    get_settings.cache_clear()


def start_local_backend() -> str:
    """Initialize data and run FastAPI on loopback in a daemon thread."""

    settings = get_settings()
    _bootstrap_data()
    base_url = f"http://{settings.internal_api_host}:{settings.internal_api_port}"
    if _is_healthy(base_url):
        return base_url

    from backend.main import app

    config = uvicorn.Config(
        app,
        host=settings.internal_api_host,
        port=settings.internal_api_port,
        log_level=settings.log_level.lower(),
        access_log=False,
    )
    server = uvicorn.Server(config)
    thread = threading.Thread(
        target=server.run,
        name="aquapu-local-api",
        daemon=True,
    )
    thread.start()
    for _ in range(60):
        if _is_healthy(base_url):
            return base_url
        if not thread.is_alive():
            break
        time.sleep(0.25)
    raise RuntimeError(f"FastAPI failed to start at {base_url}.")


def _bootstrap_data() -> None:
    settings = get_settings()
    engine = get_engine()
    init_db(engine)
    if not settings.bootstrap_demo_data:
        return

    with Session(engine) as session:
        seed_demo_experiments(session, generate_demo_experiments())

    knowledge_directory = PROJECT_ROOT / "data" / "demo" / "knowledge_base"
    if not knowledge_directory.exists():
        return
    vector_store = ChromaVectorStore(
        settings.chroma_persist_dir,
        create_llm_client(settings),
    )
    with Session(engine) as session:
        repository = DocumentRepository(session)
        for path in sorted(knowledge_directory.glob("*.md")):
            ingest_knowledge_document(
                content=path.read_bytes(),
                filename=path.name,
                metadata=DocumentMetadata(
                    title=path.stem.replace("_", " ").title(),
                    document_type="technical_note",
                    collection_name="literature_chunks",
                    publication_year=2025,
                    property_tags=path.stem.split("_")[:5],
                ),
                repository=repository,
                vector_store=vector_store,
                settings=settings,
            )
    with Session(engine) as session:
        model_repository = ModelRepository(session)
        details = ExperimentRepository(session).all_details(source_type="synthetic")
        for target in ("dry_peel_n_15mm", "wet_peel_n_15mm", "viscosity_mpas"):
            if model_repository.latest_for_target(target) is None:
                card, _ = train_property_model(
                    details,
                    TrainModelRequest(target=target, model_scope="pre_experiment"),
                    settings.model_artifact_dir,
                )
                model_repository.save(card)
    LOGGER.info("Streamlit bootstrap completed")


def _is_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(  # noqa: S310 - loopback URL is configuration controlled
            f"{base_url}/api/v1/live",
            timeout=0.5,
        ) as response:
            return response.status == 200
    except OSError:
        return False
