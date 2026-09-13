from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_compose_uses_formal_index_embedding_and_readiness() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text())
    backend = compose["services"]["aquapu-backend"]
    frontend = compose["services"]["aquapu-frontend"]

    assert backend["environment"]["APP_ENV"] == "${APP_ENV:-development}"
    assert backend["environment"]["EMBEDDING_PROVIDER"] == "${EMBEDDING_PROVIDER:-local}"
    assert backend["environment"]["LLM_PROVIDER"] == "${LLM_PROVIDER:-deepseek}"
    assert backend["environment"]["AQUAPU_ALLOW_REAL_API"] == (
        "${AQUAPU_ALLOW_REAL_API:-true}"
    )
    assert backend["environment"]["PUBLIC_DEMO"] == "${PUBLIC_DEMO:-false}"
    assert backend["environment"]["AQUAPU_API_TOKEN"] == "${AQUAPU_API_TOKEN:-}"
    assert backend["ports"] == [
        "${BACKEND_BIND_HOST:-127.0.0.1}:${BACKEND_PORT:-8000}:8000"
    ]
    assert frontend["ports"] == [
        "${FRONTEND_BIND_HOST:-127.0.0.1}:${FRONTEND_PORT:-8501}:8501"
    ]
    assert "aquapu-model-cache:/home/appuser/.cache/chroma" in backend["volumes"]
    assert "aquapu-model-cache" in compose["volumes"]
    assert "/api/v1/live" in backend["healthcheck"]["test"][-1]
    assert backend["healthcheck"]["timeout"] == "30s"
    assert backend["healthcheck"]["start_period"] == "60s"


def test_frontend_defaults_to_formal_release_search() -> None:
    content = (PROJECT_ROOT / "frontend/app.py").read_text(encoding="utf-8")
    formal = '"Human-reviewed releases (SQL + ChromaDB)"'
    working = '"Active Stage 3C working artifacts"'

    assert content.index(formal) < content.index(working)
    assert "Stage 3C working records" in content


def test_images_include_runtime_configuration() -> None:
    for filename in ("Dockerfile.backend", "Dockerfile.frontend"):
        content = (PROJECT_ROOT / filename).read_text(encoding="utf-8")
        assert "COPY config ./config" in content


def test_images_cache_dependencies_before_copying_source() -> None:
    for filename in ("Dockerfile.backend", "Dockerfile.frontend"):
        content = (PROJECT_ROOT / filename).read_text(encoding="utf-8")

        pyproject_copy = content.index("COPY pyproject.toml ./")
        dependency_install = content.index("-r /tmp/runtime-requirements.txt")
        backend_copy = content.index("COPY backend ./backend")
        frontend_copy = content.index("COPY frontend ./frontend")

        assert pyproject_copy < dependency_install < backend_copy
        assert dependency_install < frontend_copy
        assert "PYTHONPATH=/app" in content
        assert "pip install --no-cache-dir" in content
        project_install = (
            "pip install --no-cache-dir "
            "-i https://mirrors.aliyun.com/pypi/simple/ ."
        )
        assert project_install not in content


def test_backend_image_and_make_target_include_admin_console() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile.backend").read_text(encoding="utf-8")
    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")

    assert "COPY backend ./backend" in dockerfile
    assert "useradd --create-home --uid 1000 --user-group appuser" in dockerfile
    assert (PROJECT_ROOT / "backend/templates/admin_literature_jobs.html").is_file()
    assert "docker-admin-up:" in makefile
    assert (
        "docker compose up -d --build --wait --wait-timeout 300 aquapu-backend"
        in makefile
    )
    assert "docker compose config --quiet" in makefile
