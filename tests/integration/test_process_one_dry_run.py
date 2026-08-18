import json

from backend.cli import main


def test_process_one_dry_run_cli(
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
            "dry-run",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["status"] == "planned"
    assert payload["real_api_calls"] == 0
    assert (settings.heterogeneous_evaluation_root / document_id / "dry_run_plan.json").is_file()
