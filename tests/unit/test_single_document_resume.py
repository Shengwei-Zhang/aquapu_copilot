from backend.domain.single_document_pipeline import PipelineMode


def test_single_document_resume_skips_valid_checkpoints(
    single_document_workspace,
) -> None:
    _, _, document_id, service = single_document_workspace
    first = service.run(document_id=document_id, mode=PipelineMode.MOCK)
    state_path = first.artifact_paths["run_state"]
    before = state_path.read_bytes()

    second = service.run(document_id=document_id, mode=PipelineMode.MOCK)

    assert second.run_id == first.run_id
    assert second.status == "completed"
    assert state_path.read_bytes() == before
