from backend.domain.single_document_pipeline import PipelineMode


def test_single_document_dry_run_never_calls_provider(
    single_document_workspace,
) -> None:
    _, _, document_id, service = single_document_workspace
    result = service.run(document_id=document_id)

    assert result.mode == PipelineMode.DRY_RUN
    assert result.status == "planned"
    assert result.real_api_calls == 0
    assert not (service._roots(document_id)["work"] / "pages.jsonl").exists()
