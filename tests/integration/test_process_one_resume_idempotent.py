from backend.cli import main


def test_process_one_mock_resume_is_idempotent(
    single_document_workspace,
    monkeypatch,
) -> None:
    settings, manifest, document_id, _ = single_document_workspace
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)
    arguments = [
        "literature",
        "process-one",
        "--document-id",
        document_id,
        "--manifest",
        str(manifest),
        "--mode",
        "mock",
    ]
    assert main(arguments) == 0
    state = settings.heterogeneous_interim_root / document_id / "run_state.json"
    manifest_before = manifest.read_bytes()
    state_before = state.read_bytes()

    assert main(arguments) == 0

    assert manifest.read_bytes() == manifest_before
    assert state.read_bytes() == state_before
