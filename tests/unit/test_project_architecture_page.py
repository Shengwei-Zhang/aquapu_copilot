"""Regression coverage for the Streamlit project-architecture page."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_project_architecture_page_renders_core_components() -> None:
    app = AppTest.from_file(
        str(PROJECT_ROOT / "frontend/pages/project_architecture.py")
    ).run(timeout=20)

    assert not app.exception
    assert [title.value for title in app.title] == ["Project Architecture"]
    rendered_markdown = "\n".join(element.value for element in app.markdown)
    assert "Streamlit Web Application" in rendered_markdown
    assert "FastAPI + Python Services" in rendered_markdown
    assert "SQLite + SQLModel" in rendered_markdown
    assert "ChromaDB · 384 dimensions" in rendered_markdown
    assert "DeepSeek API" in rendered_markdown
