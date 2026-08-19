from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_compose_uses_formal_index_embedding_and_readiness() -> None:
    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text())
    backend = compose["services"]["aquapu-backend"]

    assert backend["environment"]["EMBEDDING_PROVIDER"] == "${EMBEDDING_PROVIDER:-local}"
    assert backend["environment"]["LLM_PROVIDER"] == "${LLM_PROVIDER:-deepseek}"
    assert backend["environment"]["AQUAPU_ALLOW_REAL_API"] == (
        "${AQUAPU_ALLOW_REAL_API:-true}"
    )
    assert backend["environment"]["PUBLIC_DEMO"] == "${PUBLIC_DEMO:-false}"
    assert backend["environment"]["AQUAPU_API_TOKEN"] == "${AQUAPU_API_TOKEN:-}"
    assert "/api/v1/ready" in backend["healthcheck"]["test"][-1]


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
