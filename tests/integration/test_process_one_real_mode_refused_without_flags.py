import json

from backend.cli import main


def test_process_one_real_mode_is_refused_without_all_flags(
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
            "real",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 2
    assert payload["status"] == "refused"
    assert payload["real_api_calls"] == 0
