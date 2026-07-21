import json

from backend.domain.single_document_pipeline import PipelineMode
from backend.services.literature.single_document_pipeline import (
    update_manifest_row_atomic,
)


def test_manifest_input_change_invalidates_downstream_stages(
    single_document_workspace,
) -> None:
    _, manifest, document_id, service = single_document_workspace
    first = service.run(document_id=document_id, mode=PipelineMode.MOCK)
    state_path = first.artifact_paths["run_state"]
    before = json.loads(state_path.read_text())
    update_manifest_row_atomic(
        manifest,
        document_id,
        {"selection_reason": "Changed source selection metadata."},
    )

    service.run(document_id=document_id, mode=PipelineMode.MOCK)
    after = json.loads(state_path.read_text())

    assert after["run_id"] == before["run_id"]
    assert after["stages"][0]["started_at"] != before["stages"][0]["started_at"]
