.PHONY: install demo-data seed ingest-docs evaluate run-backend run-frontend test lint format docker-admin-up docker-up docker-down docker-logs pilot-report pilot-review-export pilot-review-validate pilot-review-sync pilot-review-apply route-validate pilot-quality-check

PYTHON ?= $(if $(wildcard .venv/bin/python),.venv/bin/python,python3)

install:
	$(PYTHON) -m pip install -e ".[dev]"

demo-data:
	$(PYTHON) scripts/generate_demo_data.py

seed:
	$(PYTHON) scripts/seed_database.py

ingest-docs:
	$(PYTHON) scripts/ingest_demo_documents.py

evaluate:
	$(PYTHON) scripts/evaluate_system.py

run-backend:
	uvicorn backend.main:app --reload --port 8000

run-frontend:
	streamlit run frontend/app.py --server.port 8501

test:
	pytest --cov=backend --cov-report=term-missing

lint:
	ruff check .
	mypy backend scripts

format:
	ruff format .
	ruff check --fix .

docker-admin-up:
	docker compose config --quiet
	docker compose up -d --build --wait --wait-timeout 300 aquapu-backend
	@echo "Backend admin: http://$$(docker compose port aquapu-backend 8000)/admin/literature/jobs"

docker-up:
	docker compose config --quiet
	docker compose up -d --build --wait --wait-timeout 300
	@echo "Backend admin: http://$$(docker compose port aquapu-backend 8000)/admin/literature/jobs"
	@echo "Frontend: http://$$(docker compose port aquapu-frontend 8501)"

docker-down:
	docker compose down

docker-logs:
	docker compose logs --tail=200 aquapu-backend aquapu-frontend

pilot-report:
	$(PYTHON) -m backend.cli literature report

pilot-review-export:
	$(PYTHON) -m backend.cli literature review export

pilot-review-validate:
	$(PYTHON) -m backend.cli literature review validate

pilot-review-sync:
	$(PYTHON) -m backend.cli literature review sync

pilot-review-apply:
	$(PYTHON) -m backend.cli literature review apply

route-validate:
	$(PYTHON) -m backend.cli llm route validate

pilot-quality-check:
	$(PYTHON) -m pytest
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy backend scripts
	$(PYTHON) -m backend.cli llm route validate
	@if $(PYTHON) -c "from backend.core.config import Settings; s=Settings(); raise SystemExit(not all((s.unified_interim_dir / d / 'final_package_v311.json').is_file() for d in s.pilot_document_ids))"; then \
		$(PYTHON) -m backend.cli literature report && \
		$(PYTHON) -m backend.cli literature review export && \
		$(PYTHON) -m backend.cli literature review validate; \
	else \
		echo "SKIP: non-public pilot artifacts are not available"; \
	fi
