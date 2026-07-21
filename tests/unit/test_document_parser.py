"""Knowledge-document parser and chunker tests."""

from io import BytesIO

from docx import Document

from backend.services.document_parser import chunk_document, parse_document


def test_markdown_sections_preserve_structure() -> None:
    content = (
        b"# Water Resistance\n"
        b"Ionic groups can increase water uptake in a cured film.\n\n"
        b"# Verification\n"
        b"Compare matched formulations and measure wet peel.\n"
    )

    parsed = parse_document(content, "note.md")
    chunks = chunk_document(parsed, chunk_size=20, overlap=4)

    assert parsed.page_count == 1
    assert [segment.section for segment in parsed.segments] == [
        "Water Resistance",
        "Verification",
    ]
    assert chunks
    assert all(chunk.token_count <= 20 for chunk in chunks)


def test_docx_text_is_extracted() -> None:
    document = Document()
    document.add_heading("Viscosity", level=1)
    document.add_paragraph("Temperature and solids content affect comparison.")
    content = BytesIO()
    document.save(content)

    parsed = parse_document(content.getvalue(), "note.docx")
    chunks = chunk_document(parsed)

    assert parsed.segments[0].section == "Viscosity"
    assert "Temperature" in chunks[0].text
