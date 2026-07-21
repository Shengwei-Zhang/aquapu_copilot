"""Offline provider tests."""

from backend.llm.mock_client import MockLLMClient


def test_mock_text_and_embeddings_are_deterministic() -> None:
    client = MockLLMClient()

    assert client.generate_text("system", "question") == client.generate_text("system", "question")
    assert client.embed(["sample"]) == client.embed(["sample"])
    assert len(client.embed(["sample"])[0]) == 1024
