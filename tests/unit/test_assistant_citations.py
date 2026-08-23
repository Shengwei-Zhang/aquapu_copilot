"""R&D Assistant citation rendering stays precise, stable, and HTML-safe."""

from frontend.assistant_citations import build_citation_view, reference_html


def _source(entity_id: str, quote: str) -> dict[str, object]:
    return {
        "source_id": "PAT-666252D84970",
        "title": f"EX1-ADHESIVE · {entity_id}",
        "source_type": "formal_release_entity",
        "page_number": 12,
        "chunk_id": entity_id,
        "quote": quote,
        "relevance_score": 1.0,
    }


def test_legacy_document_markers_map_to_distinct_sources_in_order() -> None:
    rendered, references = build_citation_view(
        "Ethanol is reported [PAT-666252D84970]. Water is reported [PAT-666252D84970].",
        [_source("FACT-1", "190 mL ethanol"), _source("FACT-2", "20 mL water")],
    )

    assert 'href="#assistant-evidence-1"' in rendered
    assert 'href="#assistant-evidence-2"' in rendered
    assert [item["chunk_id"] for item in references] == ["FACT-1", "FACT-2"]


def test_precise_entity_marker_reuses_one_reference_number() -> None:
    rendered, references = build_citation_view(
        "Reported [PAT-666252D84970#FACT-2]. Confirmed [PAT-666252D84970#FACT-2].",
        [_source("FACT-2", "20 mL water")],
    )

    assert rendered.count('href="#assistant-evidence-1"') == 2
    assert len(references) == 1


def test_model_html_is_escaped_before_controlled_links_are_added() -> None:
    rendered, references = build_citation_view(
        '<script>alert("x")</script> [PAT-666252D84970#FACT-1]',
        [_source("FACT-1", "<b>verbatim</b>")],
    )

    assert "<script>" not in rendered
    assert "&lt;script&gt;" in rendered
    assert "&lt;b&gt;verbatim&lt;/b&gt;" in reference_html(references[0])


def test_unknown_marker_remains_plain_text() -> None:
    rendered, references = build_citation_view(
        "Unsupported [OTHER-DOC].",
        [_source("FACT-1", "190 mL ethanol")],
    )

    assert "[OTHER-DOC]" in rendered
    assert references == []
