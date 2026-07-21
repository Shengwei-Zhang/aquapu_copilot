"""Local experiment-section selection."""

from backend.services.literature.artifacts import PageArtifact, TableArtifact
from backend.services.literature.experiment_section_locator import (
    locate_experiment_sections,
)


def test_experiment_section_locator_includes_related_table() -> None:
    pages = [
        PageArtifact(
            document_id="DOC-1",
            page_number=1,
            text="Introduction",
            character_count=12,
        ),
        PageArtifact(
            document_id="DOC-1",
            page_number=2,
            text="实验部分 水性聚氨酯制备 配方",
            character_count=17,
        ),
    ]
    tables = [
        TableArtifact(
            document_id="DOC-1",
            table_id="T-1",
            page_number=2,
            rows=[["Sample", "IPDI"]],
        )
    ]
    result = locate_experiment_sections("DOC-1", pages, tables)
    assert result.candidate_sections
    assert "T-1" in result.candidate_sections[0].related_table_ids
