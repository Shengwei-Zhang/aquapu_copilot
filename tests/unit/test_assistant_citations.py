"""R&D Assistant citation rendering stays precise, stable, and HTML-safe."""

from frontend.assistant_citations import (
    build_citation_view,
    build_readable_answer_view,
    reference_html,
)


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


def test_records_from_the_same_source_passage_share_one_reference() -> None:
    shared_quote = "The source paragraph supports two separately extracted materials."
    rendered, references = build_citation_view(
        "Ethanol is reported [PAT-666252D84970#FACT-1]. "
        "Water is reported [PAT-666252D84970#FACT-2].",
        [_source("FACT-1", shared_quote), _source("FACT-2", shared_quote)],
    )

    assert rendered.count('href="#assistant-evidence-1"') == 2
    assert len(references) == 1
    assert len(references[0]["linked_records"]) == 2
    assert "supports 2 linked records" in reference_html(references[0])


def test_readable_view_splits_dossier_and_renders_missing_items_once() -> None:
    sections, missing_html, references = build_readable_answer_view(
        "Complete dossier for EX1. Sample identity: Formal sample "
        "[PAT-666252D84970#SMP-1]. Formulation: Ethanol is reported "
        "[PAT-666252D84970#FACT-1]. Ordered procedure: Procedure step 1: mix "
        "[PAT-666252D84970#STEP-1]. Procedure step 2: filter "
        "[PAT-666252D84970#STEP-2]. Performance results: Peel strength is 4.5 "
        "[PAT-666252D84970#MEAS-1]. Missing or unresolved information: old duplicate.",
        "Missing or unresolved information: temperature is absent "
        "[PAT-666252D84970#STEP-1]; duration is absent "
        "[PAT-666252D84970#STEP-2]",
        [
            _source("SMP-1", "sample"),
            _source("FACT-1", "formulation"),
            _source("STEP-1", "procedure"),
            _source("STEP-2", "procedure"),
            _source("MEAS-1", "measurement"),
        ],
    )

    assert [section["title"] for section in sections] == [
        "Sample identity",
        "Formulation",
        "Ordered procedure",
        "Performance results",
    ]
    assert "<ol>" in sections[2]["html"]
    assert "old duplicate" not in missing_html
    assert missing_html.count("<li>") == 2
    assert len(references) == 4


def test_reference_card_uses_a_short_reading_preview() -> None:
    rendered, references = build_citation_view(
        "Reported [PAT-666252D84970#FACT-1].",
        [_source("FACT-1", "x" * 500)],
    )

    assert rendered
    card = reference_html(references[0])
    assert "x" * 280 not in card
    assert "…" in card
