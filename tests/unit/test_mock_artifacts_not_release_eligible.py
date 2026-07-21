import json

from backend.domain.single_document_pipeline import PipelineMode


def test_mock_artifacts_are_not_release_eligible(
    single_document_workspace,
) -> None:
    _, _, document_id, service = single_document_workspace

    result = service.run(document_id=document_id, mode=PipelineMode.MOCK)

    assert result.provider_mode == "mock"
    assert result.analysis_eligible is False
    assert result.modeling_eligible is False
    assert result.real_api_calls == 0
    eligibility = json.loads(
        (result.artifact_paths["final_package"].parent / "artifact_eligibility.json").read_text()
    )
    assert eligibility["provider_mode"] == "mock"
    assert eligibility["release_eligible"] is False
