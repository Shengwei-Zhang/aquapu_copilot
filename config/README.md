# Configuration map

Runtime and tool configuration is intentionally split by responsibility.

## Versioned application configuration

| File | Responsibility |
| --- | --- |
| `config/deepseek_routing.yaml` | Versioned DeepSeek routes, model tiers, thinking modes, token limits, timeouts, retries, and concurrency |
| `config/literature_extraction_v2.yaml` | Literature V2 schema, prompt, extraction, validation, and artifact settings |
| `.env.example` | Safe environment-variable template; copy to the Git-ignored `.env` for each deployment |

## Build and developer configuration

| File | Responsibility |
| --- | --- |
| `pyproject.toml` | Python package metadata, dependencies, pytest, Ruff, and mypy settings |
| `docker-compose.yml` | Backend/frontend service topology, ports, volumes, health checks, and runtime environment |
| `Dockerfile.backend` | FastAPI image |
| `Dockerfile.frontend` | Streamlit image |
| `Makefile` | Common local commands |
| `.pre-commit-config.yaml` | Local pre-commit hooks |
| `.dockerignore` | Docker build-context exclusions |
| `.gitignore` | Source-control exclusions for secrets and generated/private artifacts |

These conventional build files remain at the repository root because Python,
Docker, Git, Compose, and pre-commit discover them there. Historical product
specifications and checklists are stored under `docs/archive/`.

## Rules

- Never commit `.env` or API keys.
- Update route versions when route semantics change.
- Validate changes with `python -m backend.cli llm route validate`.
- Run `docker compose config` after changing Compose or environment wiring.
- Keep formal-data paths outside Docker images; `data/` is a runtime volume.
