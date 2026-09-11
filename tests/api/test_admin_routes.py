"""Backend administration page contract tests."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.main import create_app


def test_backend_root_opens_literature_job_admin() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/", follow_redirects=False)

    assert response.status_code == 307
    assert response.headers["location"] == "/admin/literature/jobs"


def test_literature_job_admin_is_same_origin_and_contains_crud_controls() -> None:
    with TestClient(create_app()) as client:
        response = client.get("/admin/literature/jobs")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["referrer-policy"] == "no-referrer"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert "创建任务" in response.text
    assert "任务查询" in response.text
    assert "任务状态操作" in response.text
    assert "永久删除任务" in response.text
    query_card = response.text[
        response.text.index("<h2>任务查询</h2>") : response.text.index("<h2>任务详情</h2>")
    ]
    assert 'id="job-rows"' in query_card
    assert 'id="confirm-delete"' in query_card
    assert 'id="delete-job"' in query_card
    assert 'selectButton.textContent = "选择"' in response.text
    assert 'rowDeleteButton.textContent = "删除"' in response.text
    assert "rowDeleteButton.disabled = activeStatuses.has(job.status)" in response.text
    assert 'const jobsPath = "/api/v1/literature/jobs"' in response.text
    assert "/budget-estimate?target_stage=" in response.text
    assert "recommended_cumulative_budget" in response.text
    assert "Number.isInteger(value)" in response.text
    assert "value >= minimum" in response.text
    assert 'modeInput.value === "deepseek"' in response.text
    assert 'id="disable-cumulative-budget"' in response.text
    assert "enforce_cumulative_budget: !disableCumulativeBudget.checked" in response.text
    assert '[...baseTargetStages, "stage4b_ai"]' in response.text
    assert 'value="80"' not in response.text
    assert 'value="2000000"' not in response.text
    assert 'value="500000"' not in response.text
    assert 'accept=".pdf,.docx,.txt,.md,.markdown"' in response.text
    assert '<option value="mixed">' in response.text
    assert '<option value="supporting_information">' in response.text
    assert "127.0.0.1" not in response.text
    assert "localhost" not in response.text


def test_streamlit_frontend_does_not_expose_task_deletion() -> None:
    source = Path("frontend/app.py").read_text(encoding="utf-8")
    client_source = Path("frontend/api_client.py").read_text(encoding="utf-8")

    assert "Delete uploaded task" not in source
    assert "Delete task and all local data" not in source
    assert "delete_literature_job" not in source
    assert "delete_literature_job" not in client_source
