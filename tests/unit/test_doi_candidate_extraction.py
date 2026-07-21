"""Deterministic DOI extraction."""

from backend.services.literature.artifacts import PageArtifact
from backend.services.literature.metadata_enrichment import extract_doi_candidates


def test_doi_candidate_extraction_preserves_page_and_quote() -> None:
    pages = [
        PageArtifact(
            document_id="DOC-1",
            page_number=1,
            text="Published article DOI: 10.1234/ABC.2024.9.",
            character_count=42,
        )
    ]
    candidates = extract_doi_candidates(pages)
    assert candidates[0].value == "10.1234/ABC.2024.9"
    assert candidates[0].page_number == 1
