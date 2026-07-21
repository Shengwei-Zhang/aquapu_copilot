from backend.domain.single_document_pipeline import PipelineMode


def test_non_gold_document_never_receives_fake_gold_pass(
    single_document_workspace,
) -> None:
    _, _, document_id, service = single_document_workspace

    result = service.run(
        document_id=document_id,
        mode=PipelineMode.DRY_RUN,
    )

    assert result.gold_status == "not_available"
