from fastapi.testclient import TestClient

from backend.main import app


def test_routing_policy_matches_current_policy() -> None:
    response = TestClient(app).get("/api/v1/llm/routing/policy")
    assert response.status_code == 200
    payload = response.json()
    assert payload["version"] == "ds-routing-v1.2"
    assert payload["allow_model_fallback"] is False
    assert (
        payload["procedure_branch_default"]["reasoning_effort"] == "high"
    )
