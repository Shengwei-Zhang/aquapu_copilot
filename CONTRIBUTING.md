# Contributing

Thank you for contributing to AquaPU R&D Copilot.

## Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
cp .env.example .env
```

## Quality checks

Before opening a pull request:

```bash
pytest -m "not deepseek_smoke"
ruff check .
mypy backend scripts
python scripts/validate_source_manifest.py --public
git diff --check
```

Do not run a real provider smoke test unless the change specifically requires
it and you have explicitly opted in locally. Never commit the resulting
responses, logs, caches, or credentials.

## Pull requests

- Keep changes focused and explain the user or engineering outcome.
- Add tests for behavior changes.
- Preserve evidence, provenance, and human-review boundaries.
- Use deterministic processing where rules are unambiguous.
- Do not add copyrighted papers, private documents, review workbooks,
  databases, vector indexes, trained models, or API responses.
- Do not modify Gold assertions merely to make a failing implementation pass.

## Data changes

Only synthetic, de-identified, or legally redistributable data may be proposed.
Describe its origin and intended use in the pull request. See
`docs/DATA_POLICY.md`.

## Security

Do not open a public issue containing credentials or sensitive data. Follow
`SECURITY.md` for private reporting guidance.
