"""Extraction review context is exact rather than whole-document fallback."""

from pathlib import Path
from types import SimpleNamespace

from backend.api.routers import extraction_reviews
from backend.services.literature.artifacts import PageArtifact, TableArtifact


def test_empty_context_request_returns_no_document_content(monkeypatch) -> None:
    monkeypatch.setattr(
        extraction_reviews,
        "get_settings",
        lambda: SimpleNamespace(literature_interim_dir=Path("unused")),
    )
    monkeypatch.setattr(
        extraction_reviews,
        "read_pages",
        lambda *_: [
            PageArtifact(
                document_id="DOC-1",
                page_number=1,
                text="unrelated page",
                character_count=14,
            )
        ],
    )
    monkeypatch.setattr(
        extraction_reviews,
        "read_tables",
        lambda *_: [
            TableArtifact(
                document_id="DOC-1",
                table_id="TBL-1",
                page_number=1,
                rows=[["unrelated"]],
            )
        ],
    )

    result = extraction_reviews.source_context("DOC-1", pages="", table_ids="")

    assert result["pages"] == []
    assert result["tables"] == []


def test_context_filters_pages_and_tables_by_exact_locator(monkeypatch) -> None:
    monkeypatch.setattr(
        extraction_reviews,
        "get_settings",
        lambda: SimpleNamespace(literature_interim_dir=Path("unused")),
    )
    monkeypatch.setattr(
        extraction_reviews,
        "read_pages",
        lambda *_: [
            PageArtifact(
                document_id="DOC-1",
                page_number=number,
                text=f"page {number}",
                character_count=6,
            )
            for number in (1, 2, 3)
        ],
    )
    monkeypatch.setattr(
        extraction_reviews,
        "read_tables",
        lambda *_: [
            TableArtifact(
                document_id="DOC-1",
                table_id=f"TBL-{number}",
                page_number=2,
                rows=[[str(number)]],
            )
            for number in (1, 2)
        ],
    )

    result = extraction_reviews.source_context(
        "DOC-1",
        pages="2",
        table_ids="TBL-2",
    )

    assert [item["page_number"] for item in result["pages"]] == [2]
    assert [item["table_id"] for item in result["tables"]] == ["TBL-2"]
    assert result["missing_pages"] == []
    assert result["missing_table_ids"] == []

