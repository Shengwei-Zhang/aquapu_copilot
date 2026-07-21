"""Prompt files must carry cache-visible versions."""

from backend.services.literature.prompts import load_prompt


def test_prompt_version_recorded() -> None:
    content, version = load_prompt("literature_metadata_extraction.txt")
    assert version == "literature-metadata-v1"
    assert "PROMPT_VERSION" in content
