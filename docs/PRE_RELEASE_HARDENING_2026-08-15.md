# Pre-release hardening — 2026-08-15

## Result

The deterministic pre-release repair completed without DeepSeek, mock,
fallback, or OCR calls. Upstream extraction and review artifacts were not
modified. Every change was published as a superseding, append-only formal
release with the prior release retained as lineage.

## Formal data plane

- Active releases: 25
- Formal entities: 469
- Formal evidence anchors: 1,208
- Formal vectors: 469
- Formal Measurements: 30
- Formal Measurement orphans: 0
- Empty bound evidence: 0
- `not_computable` records in the formal package: 0
- Entities carrying an excluded release status: 0
- Entities carrying a pending review state: 0

The 15 `not_computable` DerivedFeature assessments from
`LIT-1424950D5CED` remain available in the append-only nonformal sidecar. Two
legacy empty EvidenceAnchors were removed from the formal projection after all
affected entities were verified to retain non-empty evidence.

AI-delegated releases intentionally retain `human_review_status=not_reviewed`;
their formal authority is `ai_final_delegated`, not a fabricated human review.
The search API now returns that authority explicitly.

## Retrieval and UI

- Released native-text documents indexed: 25/25
- Real full-text Chroma chunks: 590
- Formal entity Chroma vectors: 469
- Streamlit default literature view: formal SQL/Chroma releases
- Stage 3C view: explicitly labelled as a working/audit view

Real-literature RAG now searches both native source chunks and formal entities.
The source-chunk index is deterministic and uses local embeddings only.

## Deployment safety

- Docker defaults to `PUBLIC_DEMO=true`, so persistence mutations are blocked.
- Private production writes require `AQUAPU_API_TOKEN` and a matching Bearer
  token from the frontend or API client.
- Production readiness fails closed if writable mode has no configured token.
- Route-validation CSV files use LF line endings so generated validation output
  no longer introduces `git diff --check` whitespace failures.

## Product boundary

This hardening makes the reviewed release/search plane suitable for controlled
deployment. It does not establish unattended quantitative extraction quality:
only 30 formal Measurements exist and 21 of 25 released documents contain no
formal Measurement. Public claims should therefore remain limited to
evidence-grounded literature search and human/AI-reviewed structured retrieval.

Authoritative artifacts are under:

`data/real_data/literature/14_release_hardening/pre-release-hardening-r1/`
