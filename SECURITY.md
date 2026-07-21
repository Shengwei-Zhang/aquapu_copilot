# Security Policy

## Reporting a vulnerability

Do not disclose security vulnerabilities, API keys, tokens, passwords, private
documents, or provider responses in a public GitHub issue.

Use GitHub's private vulnerability reporting feature for this repository. If
that feature is unavailable, contact the repository owner through the private
contact method listed on the owner's GitHub profile and provide only the
minimum information required to reproduce the issue.

Include:

- the affected component and version or commit;
- reproduction steps;
- expected impact; and
- a suggested mitigation, if available.

Do not include real research documents or credentials in the report.

## API key handling

- Store keys only in local `.env` files, Streamlit Secrets, or a managed secret
  store.
- Never commit `.env`, `secrets.toml`, logs, shell history, or screenshots that
  contain keys.
- Use `.env.example` for variable names and safe placeholders only.
- Do not submit API keys in GitHub issues, pull requests, discussions, or CI
  logs.
- If a key may have leaked, rotate or revoke it immediately, review provider
  usage, and remove it from Git history before publishing.

## Scope

This release candidate is a local demonstration and has not undergone an
independent security audit. It does not provide enterprise authentication,
authorization, tenant isolation, or production hardening.
