import hashlib

from backend.domain.single_document_pipeline import PipelineMode


def test_process_one_does_not_touch_pilot_artifacts(
    single_document_workspace,
) -> None:
    settings, _, document_id, service = single_document_workspace
    protected = [
        settings.review_path(settings.pilot_extraction_workbook_name),
        settings.review_path(settings.ai_review_candidate_name),
        *[
            settings.unified_interim_dir / pilot_id / "final_package_v311.json"
            for pilot_id in settings.pilot_document_ids
        ],
        settings.gold_dir / "pilot_gold.json",
    ]
    for index, path in enumerate(protected):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(f"protected-{index}".encode())
    before = {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected}

    result = service.run(document_id=document_id, mode=PipelineMode.MOCK)

    assert result.pilot_artifacts_modified is False
    assert {path: hashlib.sha256(path.read_bytes()).hexdigest() for path in protected} == before
