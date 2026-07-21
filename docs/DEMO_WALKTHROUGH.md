# 3–5 Minute Demo Walkthrough

## Preparation

```bash
make demo-data
make seed
make ingest-docs
make run-backend
# in another terminal
make run-frontend
```

Open `http://localhost:8501`.

## 1. Traceable data

Open **Experiment Explorer**, filter by formulation family or substrate, select
an experiment, and show normalized components, process conditions,
characterization results, provenance, charts, and nearest experiments.

## 2. Evidence-grounded assistant

Open **R&D Assistant** and ask:

> What strategies may improve water resistance in waterborne polyurethane?

Show routing, source IDs, quotes, retrieval scores, conflicting-evidence
language, and suggested verification.

## 3. Transparent property modeling

Open **Property Analytics**. Show missingness, group comparisons, Spearman
associations, and train a pre-experiment dry-peel model. Review baseline
comparison, cross-validation metrics, actual-versus-predicted values, residuals,
feature contributions, and model limitations.

## 4. Bounded next experiment

Open **Next Experiment Designer**. Select a substrate pair, approved raw
materials, target values, and process ranges. Generate candidates and show three
ranked hypotheses with uncertainty, OOD score, nearest experiments, risk flags,
and validation tests.

## 5. Traceable report

Open **Report Center**, create a formulation optimization or project progress
report, inspect source references and limitations, then download the Markdown.

## Engineering evidence

Show `/docs`, `pytest`, `ruff check .`, `mypy backend`, Docker Compose, and the
GitHub Actions workflow. Conclude with the synthetic-data and responsible-use
boundary.
