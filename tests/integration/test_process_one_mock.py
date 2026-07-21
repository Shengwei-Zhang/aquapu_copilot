import json

from backend.cli import main


def test_process_one_mock_cli_runs_all_stages(
    single_document_workspace,
    monkeypatch,
    capsys,
) -> None:
    settings, manifest, document_id, _ = single_document_workspace
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)

    code = main(
        [
            "literature",
            "process-one",
            "--document-id",
            document_id,
            "--manifest",
            str(manifest),
            "--mode",
            "mock",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "completed"
    assert payload["provider_mode"] == "mock"
    assert payload["analysis_eligible"] is False
    assert payload["real_api_calls"] == 0
    assert len(payload["completed_stages"]) == 13
