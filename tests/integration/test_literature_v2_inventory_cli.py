"""Safe corpus CLI integration tests with no provider or database access."""

import json
from pathlib import Path

from backend.cli import main
from backend.core.config import Settings
from backend.domain.literature_v2 import (
    CorpusManifestEntry,
    DocumentLanguage,
    DocumentType,
    ManifestStatus,
    SourceFormat,
)
from backend.services.literature.corpus_manifest import (
    stable_document_id,
    write_manifest,
)
from backend.services.literature.parsers.base import sha256_file

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def test_validate_manifest_is_read_only(tmp_path: Path, monkeypatch, capsys) -> None:
    settings, manifest, _ = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)
    before = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}

    code = main(
        [
            "literature",
            "corpus",
            "validate-manifest",
            "--manifest",
            str(manifest),
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    after = {path.relative_to(tmp_path) for path in tmp_path.rglob("*")}

    assert code == 0
    assert payload["valid"] is True
    assert before == after


def test_inventory_missing_manifest_writes_proposal_only_to_dry_run(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    settings, _, _ = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)
    missing = settings.literature_v2_corpus_root / "01_manifest" / "missing.csv"

    code = main(
        [
            "literature",
            "corpus",
            "inventory",
            "--manifest",
            str(missing),
            "--dry-run",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["summary"]["proposed_entries"] == 1
    assert missing.exists() is False
    assert (
        settings.literature_v2_dry_run_reports_root / "corpus_summary/proposed_manifest.csv"
    ).is_file()
    assert not settings.literature_v2_parsed_root.exists()


def test_parse_one_dry_run_writes_no_formal_artifact_or_database(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    settings, manifest, document_id = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)

    code = main(
        [
            "literature",
            "corpus",
            "parse-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--mode",
            "dry-run",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)

    assert code == 0
    assert payload["provider_calls"] == 0
    assert payload["database_writes"] == 0
    assert not settings.literature_v2_parsed_root.exists()
    assert not list(tmp_path.rglob("*.db"))
    assert "06_reports/dry_run" in payload["output_path"]


def test_parse_one_mock_local_writes_versioned_artifact_set(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    settings, manifest, document_id = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)

    code = main(
        [
            "literature",
            "corpus",
            "parse-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--mode",
            "mock-local",
            "--json-output",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    output = settings.literature_v2_parsed_root / document_id

    assert code == 0
    assert payload["provider_calls"] == 0
    assert {
        "source_document.json",
        "document_profile.json",
        "pages.jsonl",
        "blocks.jsonl",
        "tables.jsonl",
        "corrections.jsonl",
        "parse_summary.json",
        "artifact_manifest.json",
    } <= {path.name for path in output.iterdir()}


def test_parse_one_refuses_real_mode_and_gold_id(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    settings, manifest, document_id = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)

    real_code = main(
        [
            "literature",
            "corpus",
            "parse-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--mode",
            "real",
            "--json-output",
        ]
    )
    real_payload = json.loads(capsys.readouterr().out)
    gold_code = main(
        [
            "literature",
            "corpus",
            "parse-one",
            "--manifest",
            str(manifest),
            "--document-id",
            "LIT-BF8CB545F1A3",
            "--mode",
            "dry-run",
            "--json-output",
        ]
    )
    gold_payload = json.loads(capsys.readouterr().out)

    assert real_code == 2
    assert real_payload["status"] == "refused"
    assert gold_code == 2
    assert "excluded" in gold_payload["error"]


def test_stage2_cli_dry_mock_report_and_real_safety(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    settings, manifest, document_id = _workspace(tmp_path)
    monkeypatch.setattr("backend.cli.Settings", lambda: settings)
    dry_code = main(
        [
            "literature",
            "corpus",
            "profile-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--mode",
            "dry-run",
            "--json-output",
        ]
    )
    dry = json.loads(capsys.readouterr().out)
    classify_code = main(
        [
            "literature",
            "corpus",
            "classify-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--mode",
            "mock-local",
            "--json-output",
        ]
    )
    classified = json.loads(capsys.readouterr().out)
    report_code = main(
        [
            "literature",
            "corpus",
            "stage2-report",
            "--document-id",
            document_id,
            "--mode",
            "mock-local",
            "--json-output",
        ]
    )
    report = json.loads(capsys.readouterr().out)
    real_code = main(
        [
            "literature",
            "corpus",
            "stage2-pilot-one",
            "--manifest",
            str(manifest),
            "--document-id",
            document_id,
            "--max-billable-calls",
            "12",
            "--max-input-tokens",
            "60000",
            "--max-output-tokens",
            "24000",
            "--json-output",
        ]
    )
    real = json.loads(capsys.readouterr().out)

    assert dry_code == 0
    assert dry["provider_calls"] == 0
    assert classify_code == 0
    assert classified["status"] == "classified"
    assert classified["real_provider_calls"] == 0
    assert report_code == 0
    assert report["status"] == "classified"
    assert real_code == 2
    assert real["provider_calls"] == 0


def _workspace(tmp_path: Path) -> tuple[Settings, Path, str]:
    corpus_root = tmp_path / "data/real_data/literature"
    corpus_root.mkdir(parents=True)
    source = corpus_root / "synthetic.md"
    source.write_text(
        "# Synthetic heading\n\n"
        "A sufficiently long synthetic paragraph for local parser validation. " * 3,
        encoding="utf-8",
    )
    digest = sha256_file(source)
    document_id = stable_document_id(DocumentType.UNKNOWN, digest)
    entry = CorpusManifestEntry(
        document_id=document_id,
        original_file_name=source.name,
        relative_path=source.name,
        sha256=digest,
        file_size_bytes=source.stat().st_size,
        language=DocumentLanguage.EN,
        document_type=DocumentType.UNKNOWN,
        status=ManifestStatus.PENDING,
        source_format=SourceFormat.MARKDOWN,
    )
    manifest = corpus_root / "01_manifest/corpus_manifest.csv"
    write_manifest(manifest, [entry])
    settings = Settings(
        _env_file=None,
        project_root=tmp_path,
        literature_v2_config=PROJECT_ROOT / "config/literature_extraction_v2.yaml",
        deepseek_routing_config=PROJECT_ROOT / "config/deepseek_routing.yaml",
        literature_v2_corpus_root=corpus_root,
        literature_v2_manifest_path=manifest,
        literature_v2_parsed_root=corpus_root / "02_parsed/documents",
        literature_v2_stage2_root=corpus_root / "03_stage2/documents",
        literature_v2_reports_root=corpus_root / "06_reports",
        literature_v2_dry_run_reports_root=corpus_root / "06_reports/dry_run",
    )
    return settings, manifest, document_id
